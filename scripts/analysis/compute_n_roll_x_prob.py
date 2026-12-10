#!/usr/bin/env python3
"""
Compute empirical vs shuffled-null vs official copyWeighted theoretical probabilities
of a card appearing x times within n time-adjacent qualified 5-slot refreshes (n = 10 and n = 20;
note: non-qualified / filtered pages are skipped before sliding the window),
using the canonical dual-era unified-name loader & split_multimatch_vods.

Outputs THREE tables for each window configuration (both ALL 1,074 matches and POST-12.2 346 matches):
  1) per_active_card_prob: Across active ops in a match/level, P(card appears x = 0, 1, 2, 3, 4, >=5 times in n pages)
     - Time-adjacent qualified n pages vs within-(match, level) shuffled n pages (N_PERM = 100 permutations;
       single-round module uses N_PERM = 150)
     - 0-count bin & normalization use random 5+5 Ban level-average active count K_lv
     - Official untouched 4P copyWeighted MC theory (level-weighted to match dataset L4..L6 mix)
  2) max_card_exact_prob: P(max count of ANY card in window == x, for x = 1, 2, 3, 4, 5, >=6)
  3) max_card_tail_prob: Cumulative tail P(max count >= x, for x = 2..6)
Weighting & inference: windows are averaged within each qualified sequence, all qualified sequences
receive equal weight in the point estimate, and standard errors are clustered at the match (`video_id`) level.
"""
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv
from audited_exclusions import AUDITED_NON_ORDINARY_ROLL_IDS


def compute_for_era(label: str, rolls: pd.DataFrame, draws: pd.DataFrame, gd_v311: dict, gd_v31: dict, era_code: str) -> dict:
    # Load unified canonical name mapping (exactly matching 378fb93!)
    vis_311 = gd_v311["visible_ops"]
    vis_31 = gd_v31["visible_ops"]

    # Build op_id -> canonical name by patch_era
    id_to_name_311 = {cid: op["name"] for cid, op in vis_311.items()}
    id_to_name_31 = {cid: op["name"] for cid, op in vis_31.items()}

    r_sorted = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)
    r_ids = r_sorted["clean_roll_id"].astype(str).to_numpy()
    slot_ops = [r_sorted[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_names = [r_sorted[f"slot{i}_op_name"].to_numpy() for i in range(5)]
    slot_cfs = [r_sorted[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r_sorted["slot_frozen_mask"]]
    rk = r_sorted["k_slots"].to_numpy()
    rcb = r_sorted["is_clean_baseline_roll"].to_numpy(dtype=bool)
    rspec = r_sorted["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r_sorted["is_single_slot_mutate"].to_numpy(dtype=bool) | r_sorted["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r_sorted["frozen_carryover"].to_numpy(dtype=bool)
    rera = r_sorted["patch_era"].astype(str).to_numpy()

    # Valid canonical operator names (union of v3_1 and v3_1_1 visible ops)
    valid_names_311 = set(id_to_name_311.values())
    valid_names_31 = set(id_to_name_31.values())
    all_valid_names = valid_names_311 | valid_names_31

    # Extract clean sequences per (video_id, shop_level) for L4..L6 (5-slot clean rolls! cleaner for exact n*5 slot theory!)
    # Also compute for L3..L6 (matching near20_curve.py's exact 436 sequences!)
    def analyze_windows(n_win: int, lv_min: int, require_5slots: bool, filter_sp2: bool) -> dict:
        seqs = []
        lv_weights = collections.Counter()
        n_excl_audited = 0
        for (vid, lv), grp in r_sorted.groupby(["video_id", "shop_level"], sort=False):
            lv_i = int(lv)
            if lv_i < lv_min or lv_i > 6:
                continue
            seq_rolls = []
            prev_pmap = None
            for idx in grp.index.to_numpy():
                if not rcb[idx] or rspec[idx] or rmut[idx] or rfrz[idx]:
                    continue
                if r_ids[idx] in AUDITED_NON_ORDINARY_ROLL_IDS:
                    n_excl_audited += 1
                    continue
                k = int(rk[idx]) if pd.notna(rk[idx]) else 0
                fm = frz_masks[idx]
                era_i = rera[idx]
                id_map = id_to_name_31 if era_i == "v3_1_pre1202" else id_to_name_311
                pmap = {}
                for si in range(min(5, k)):
                    if si < len(fm) and fm[si]:
                        continue
                    cf = slot_cfs[si][idx]
                    if pd.isna(cf) or float(cf) < 0.80:
                        continue
                    oid = slot_ops[si][idx]
                    nm = slot_names[si][idx]
                    canon = None
                    if isinstance(nm, str) and nm in all_valid_names:
                        canon = nm
                    elif isinstance(oid, str) and oid in id_map:
                        canon = id_map[oid]
                    if canon is not None:
                        pmap[si] = canon
                if require_5slots and len(pmap) != 5:
                    continue
                if not require_5slots and len(pmap) < 3:
                    continue
                if filter_sp2 and prev_pmap is not None:
                    sp = sum(1 for s, v in pmap.items() if prev_pmap.get(s) == v)
                    if sp >= 2:
                        continue
                prev_pmap = pmap
                seq_rolls.append(list(pmap.values()))
            if len(seq_rolls) >= n_win + 5:  # need > n_win rolls so shuffling actually differs from consecutive!
                seqs.append((str(vid), lv_i, seq_rolls))
                lv_weights[lv_i] += 1

        # Observed consecutive n-roll windows vs shuffled n-roll windows (from same (vid, lv) sequence!)
        # 1) Conditional seen-card count hist: x = 1, 2, 3, 4, 5+ (sum of counts / total unique seen cards? Better: per-window avg count of cards appearing x times!)
        # 2) Unconditional per-active-card probability P(count == x) for x = 0, 1, 2, 3, 4, 5+:
        #    Using exact active pool size K_lv for each level (average active ops at level lv under 5+5 bans: L4=58.3, L5=74.8, L6=87.7)!
        # 3) Max-count in window: P(max_count == x) for x = 1, 2, 3, 4, 5, 6+!
        rng = np.random.default_rng(20261211 + n_win)
        N_PERM = 100
        # Bins for card count: 0, 1, 2, 3, 4, 5+ (6 bins)
        # Bins for max count in window: 1, 2, 3, 4, 5, 6+ (6 bins)
        obs_max_hist = np.zeros((len(seqs), 6), dtype=np.float64)
        shuf_max_hist = np.zeros((len(seqs), 6), dtype=np.float64)
        obs_card_hist = np.zeros((len(seqs), 6), dtype=np.float64)   # counts of distinct ops with x=1..5+ (bin 0 filled via K_lv)
        shuf_card_hist = np.zeros((len(seqs), 6), dtype=np.float64)
        obs_slots_mean = np.zeros(len(seqs), dtype=np.float64)

        # Average active ops by level under official 5+5 bans (computed cleanly below too)
        # First compute exact active ops distribution & theoretical curves matched to lv_weights!
        cfg = json.load(open(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1" / "config.json", encoding="utf-8"))
        pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
        core_b, addon_b = list(gd_v311["core_bonds"]), list(gd_v311["addon_bonds"])
        vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_311.items()]

        K_mean_by_lv = {}
        theo_card_by_lv = {}
        theo_max_by_lv = {}
        rng_th = np.random.default_rng(777 + n_win)
        N_BAN_SIM = 400
        N_TRIALS_PER_BAN = 25  # 10,000 pure-random MC windows per shop level!
        for lv_t in range(lv_min, 7):
            if lv_weights[lv_t] == 0:
                continue
            k_sum = 0.0
            c_hist = np.zeros(6, dtype=np.float64)
            m_hist = np.zeros(6, dtype=np.float64)
            tot_trials = 0
            for _ in range(N_BAN_SIM):
                oc_off = set(rng_th.choice(core_b, 5, replace=False))
                oa_off = set(rng_th.choice(addon_b, 5, replace=False))
                act = [pc_4p[tr] for _, tr, oc, oa in vis_list if tr <= lv_t and ((not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True))]
                K = len(act)
                k_sum += K
                p_vec = np.array(act, dtype=np.float64)
                p_vec /= p_vec.sum()
                # Exact per-roll without-replacement (5 slots/roll for L4-6, 4 slots/roll for L3)
                k_sl = 4 if lv_t == 3 else 5
                # Fast vectorized binomial/multinomial or exact per-roll draw
                # For 5 slots without replacement out of ~1500-2150 copies, exact copy-level draw per roll:
                pool_ids = np.repeat(np.arange(K), act)
                N_cop = len(pool_ids)
                for _tr in range(N_TRIALS_PER_BAN):
                    counts = np.zeros(K, dtype=np.int32)
                    for _r in range(n_win):
                        picks = pool_ids[rng_th.choice(N_cop, size=k_sl, replace=False)]
                        for pk in picks:
                            counts[pk] += 1
                    mx = int(counts.max())
                    m_hist[min(mx, 6) - 1] += 1
                    # Card histogram 0..5+ normalized by K
                    for x in range(5):
                        c_hist[x] += float(np.sum(counts == x)) / K
                    c_hist[5] += float(np.sum(counts >= 5)) / K
                    tot_trials += 1
            K_mean_by_lv[lv_t] = k_sum / N_BAN_SIM
            theo_card_by_lv[lv_t] = c_hist / tot_trials
            theo_max_by_lv[lv_t] = m_hist / tot_trials

        # Now compute observed & shuffled across all sequences
        for si, (vid, lv_i, seq_rolls) in enumerate(seqs):
            L = len(seq_rolls)
            K_lv = K_mean_by_lv[lv_i]
            # Stride to sample evenly without wasting time
            stride = max(1, (L - n_win) // 10)
            starts = list(range(0, L - n_win + 1, stride))
            for st in starts:
                win = seq_rolls[st:st + n_win]
                obs_slots_mean[si] += sum(len(x) for x in win)
                cnt = collections.Counter(o for roll in win for o in roll)
                mx = max(cnt.values()) if cnt else 1
                obs_max_hist[si, min(mx, 6) - 1] += 1.0
                k_win = max(K_lv, float(len(cnt)))
                for c_val in cnt.values():
                    obs_card_hist[si, min(c_val, 5)] += 1.0 / k_win
                obs_card_hist[si, 0] += (k_win - len(cnt)) / k_win
            obs_max_hist[si] /= len(starts)
            obs_card_hist[si] /= len(starts)
            obs_slots_mean[si] /= len(starts)

            for _ in range(N_PERM):
                idxs = rng.choice(L, size=n_win, replace=False)
                cnt = collections.Counter(o for i_r in idxs for o in seq_rolls[i_r])
                mx = max(cnt.values()) if cnt else 1
                shuf_max_hist[si, min(mx, 6) - 1] += 1.0
                k_win = max(K_lv, float(len(cnt)))
                for c_val in cnt.values():
                    shuf_card_hist[si, min(c_val, 5)] += 1.0 / k_win
                shuf_card_hist[si, 0] += (k_win - len(cnt)) / k_win
            shuf_max_hist[si] /= N_PERM
            shuf_card_hist[si] /= N_PERM

        # Level-weighted theoretical average matching exact seqs level mix!
        if not seqs:
            return {
                "n_rolls_window": n_win,
                "min_qualified_pages": n_win + 5,
                "sequence_grouping_key": "(video_id, shop_level)",
                "n_sequences": 0,
                "n_matches": 0,
                "window_definition": f"time-adjacent {n_win} qualified 5-slot pages within a (match, shop_level) sequence (>={n_win + 5} qualified pages; skipped filtered pages allowed)",
                "denominator_note": "per-window K_win = max(mean_active_K(shop_level), observed_distinct_cards_in_window) so all 6 mutually exclusive bins sum identically to 100%",
                "level_mix": {},
                "mean_slots_per_window": None,
                "per_active_card_prob": [],
                "max_card_exact_prob": [],
                "max_card_tail_prob": [],
            }
        tot_s = len(seqs)
        th_card = sum(theo_card_by_lv[lv_t] * lv_weights[lv_t] for lv_t in lv_weights) / tot_s
        th_max = sum(theo_max_by_lv[lv_t] * lv_weights[lv_t] for lv_t in lv_weights) / tot_s

        # Group sequence indices by match (`video_id`) for match-clustered inference
        match_to_idxs: dict[str, list[int]] = collections.defaultdict(list)
        for si, (vid, _, _) in enumerate(seqs):
            match_to_idxs[vid].append(si)
        match_keys = sorted(match_to_idxs.keys())
        G_matches = len(match_keys)

        def summarize(obs_m, shuf_m, th_v, labels):
            rows = []
            for j, lb in enumerate(labels):
                o_mn = float(obs_m[:, j].mean() * 100.0)
                s_mn = float(shuf_m[:, j].mean() * 100.0)
                d_seq = (obs_m[:, j] - shuf_m[:, j]) * 100.0
                diff = float(d_seq.mean())
                # Match-clustered cluster-robust SE (accounting for multiple sequences per match)
                if G_matches >= 2:
                    # Cluster residual sum of weights = sum_{i in g} (d_i - mean_d)
                    c_res = np.array([float(np.sum(d_seq[match_to_idxs[mk]] - diff)) for mk in match_keys], dtype=np.float64)
                    se_mc = math.sqrt(float(np.sum(c_res ** 2)) / (len(seqs) ** 2) * (G_matches / (G_matches - 1)))
                    p_mc = None if filter_sp2 else (float(2.0 * stats.t.sf(abs(diff / se_mc), df=G_matches - 1)) if se_mc > 1e-12 else None)
                else:
                    se_mc = None
                    p_mc = None
                rows.append({
                    "x_label": lb,
                    "obs_pct": round(o_mn, 3),
                    "shuf_pct": round(s_mn, 3),
                    "theory_pct": round(float(th_v[j] * 100.0), 3),
                    "diff_obs_vs_shuf_pp": round(diff, 3),
                    "se_pp": round(se_mc, 4) if se_mc is not None else None,
                    "p_obs_vs_shuf": p_mc,
                    "se_method": "descriptive_only_post_order_filter" if filter_sp2 else "match_clustered_t",
                })
            return rows

        # Also cumulative tail P(max >= x) for x = 2, 3, 4, 5, 6!
        tail_labels = ["≥2次", "≥3次", "≥4次", "≥5次", "≥6次"]
        obs_tail = np.column_stack([obs_max_hist[:, k:].sum(axis=1) for k in range(1, 6)])
        shuf_tail = np.column_stack([shuf_max_hist[:, k:].sum(axis=1) for k in range(1, 6)])
        th_tail = np.array([th_max[k:].sum() for k in range(1, 6)])

        res_obj = {
            "n_rolls_window": n_win,
            "min_qualified_pages": n_win + 5,
            "sequence_grouping_key": "(video_id, shop_level)",
            "n_sequences": len(seqs),
            "n_matches": G_matches,
            "n_excluded_audited_non_ordinary_rolls": n_excl_audited,
            "n_permutations": N_PERM,
            "window_definition": f"time-adjacent {n_win} qualified 5-slot pages within a (match, shop_level) sequence (>={n_win + 5} qualified pages; non-qualified/filtered pages skipped before sliding window)",
            "denominator_note": "per-window K_win = max(mean_active_K(shop_level), observed_distinct_cards_in_window) so all 6 mutually exclusive bins sum identically to 100%",
            "weighting_note": "equal weight per qualified (match, level) sequence (windows averaged within sequence); SE clustered at match (video_id) level",
            "level_mix": dict(sorted(lv_weights.items())),
            "mean_slots_per_window": round(float(obs_slots_mean.mean()), 2),
            "per_active_card_prob": summarize(obs_card_hist, shuf_card_hist, th_card, ["0次", "1次", "2次", "3次", "4次", "≥5次"]),
            "max_card_exact_prob": summarize(obs_max_hist, shuf_max_hist, th_max, ["1次", "2次", "3次", "4次", "5次", "≥6次"]),
            "max_card_tail_prob": summarize(obs_tail, shuf_tail, th_tail, tail_labels),
        }
        if filter_sp2:
            res_obj["descriptive_only_note"] = (
                "Order-dependent same_pos<2 filter applied to observed sequence before shuffling without re-filtering "
                "permuted orders; differences are descriptive sensitivity diagnostics only (p omitted)."
            )
        return res_obj

    return {
        "label": label,
        "n10_L4_L6_5slot_unfiltered": analyze_windows(10, lv_min=4, require_5slots=True, filter_sp2=False),
        "n10_L4_L6_5slot_filtered": analyze_windows(10, lv_min=4, require_5slots=True, filter_sp2=True),
        "n20_L4_L6_5slot_unfiltered": analyze_windows(20, lv_min=4, require_5slots=True, filter_sp2=False),
    }


def main():
    t0 = time.time()
    gd_311 = htv.load_v311_gamedata(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1")
    gd_31 = htv.load_v311_gamedata(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1")
    rolls = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "card_draws_clean.parquet")
    rewards = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "reward_offers_clean.parquet")
    rolls, draws, rewards, _ = htv.split_multimatch_vods(rolls, draws, rewards)

    res_all = compute_for_era("ALL", rolls, draws, gd_311, gd_31, "all")
    r_post = rolls[rolls["patch_era"].astype(str) == "v3_1_1_post1202"].reset_index(drop=True)
    d_post = draws[draws["clean_roll_id"].isin(set(r_post["clean_roll_id"]))].reset_index(drop=True)
    res_post = compute_for_era("POST_1202", r_post, d_post, gd_311, gd_31, "post1202")

    # Also compute true single-round n=10 distribution directly so one command produces complete JSON!
    import check_single_rnd_n10 as csr
    res_all["n10_single_true_round_L4_L6"] = csr.run_single_true_round_n10("ALL", rolls, gd_311, gd_31)
    res_post["n10_single_true_round_L4_L6"] = csr.run_single_true_round_n10("POST_1202", r_post, gd_311, gd_31)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "all": res_all, "post_1202": res_post}
    out_p = REPO_ROOT / "results" / "n_roll_x_prob.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_p} in {time.time() - t0:.1f}s")

    for ek in ["all", "post_1202"]:
        print(f"\n================ {out[ek]['label']} ================")
        for wk in ["n10_L4_L6_5slot_unfiltered", "n10_L4_L6_5slot_filtered", "n20_L4_L6_5slot_unfiltered"]:
            w = out[ek][wk]
            print(f"  [{wk}] seqs={w['n_sequences']} lv={w['level_mix']} slots={w['mean_slots_per_window']}")
            print("    Per active card P(x times in n rolls):")
            for row in w["per_active_card_prob"]:
                ps = f"{row['p_obs_vs_shuf']:.4f}" if row["p_obs_vs_shuf"] is not None else "None"
                print(f"      {row['x_label']:4s}: Obs={row['obs_pct']:6.3f}% | Shuf={row['shuf_pct']:6.3f}% | Theory={row['theory_pct']:6.3f}% | diff={row['diff_obs_vs_shuf_pp']:+.3f}pp (p_mc={ps})")
            print("    Window MAX card exact P(max == x):")
            for row in w["max_card_exact_prob"]:
                ps = f"{row['p_obs_vs_shuf']:.4f}" if row["p_obs_vs_shuf"] is not None else "None"
                print(f"      {row['x_label']:4s}: Obs={row['obs_pct']:6.2f}% | Shuf={row['shuf_pct']:6.2f}% | Theory={row['theory_pct']:6.2f}% | diff={row['diff_obs_vs_shuf_pp']:+.2f}pp (p_mc={ps})")


if __name__ == "__main__":
    main()
