#!/usr/bin/env python3
"""
Empirical checks on dataset_mega_v3 for common community / commenter hypotheses:
  1) Same-page 2/3/4/5-of-a-kind observed counts on 5-slot clean non-frozen rolls
  2) Opening-round / first-N-rolls hidden pack?
     Uses EXACT within-(match, round, shop_level) all-pairs cross-slot permutation null
     (eliminating Simpson's Paradox from mixing 2-roll low-level rounds with >=3-roll rounds).
  3) PRNG "high tier consumes big RNG -> next roll lower tier" check
     Uses within-match stratified comparison so cross-match active-T5/T6 Ban differences
     cannot confound the lag-1 tier transition.
  4) Official L1..L6 tier probability table (copyWeighted theory vs zero-miracle real draws)
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DS = REPO_ROOT / "data" / "dataset_mega_v3"
DEFAULT_V311 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
DEFAULT_V31 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1"
DEFAULT_OUT = REPO_ROOT / "results" / "comment_challenge_checks.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DS)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_V311)
    ap.add_argument("--v31-data-dir", type=Path, default=DEFAULT_V31)
    ap.add_argument("--era", choices=["all", "post1202", "pre1202"], default="all")
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    gd = htv.build_dual_era_gamedata(args.data_dir, args.v31_data_dir)
    vis_ops = gd["visible_ops"]
    rolls = pd.read_parquet(args.dataset_dir / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(args.dataset_dir / "card_draws_clean.parquet")
    rewards = pd.read_parquet(args.dataset_dir / "reward_offers_clean.parquet")

    if args.era == "post1202":
        rolls = rolls[rolls["patch_era"] == "v3_1_1_post1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_1_post1202"].copy()
    elif args.era == "pre1202":
        rolls = rolls[rolls["patch_era"] == "v3_1_pre1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_pre1202"].copy()

    rolls, draws, rewards = htv.canonicalize_dual_era_tables(rolls, draws, rewards, gd)
    rolls, draws, rewards, _ = htv.split_multimatch_vods(rolls, draws, rewards)
    rolls, rewards, round_repair_info = htv.assign_true_round_seq(rolls, rewards)
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rvids = r["video_id"].to_numpy()
    rseq = r["refresh_seq_in_match"].to_numpy()
    rrnd_raw = r["round"].to_numpy()
    rrnd = r["true_round_seq"].to_numpy()
    rplaus = r["round_ocr_plausible"].to_numpy(dtype=bool)
    rlv = r["shop_level"].to_numpy()
    rcb = r["is_clean_baseline_roll"].to_numpy(dtype=bool)
    rzm = r["is_zero_mira_strict_roll"].to_numpy(dtype=bool)
    rspec = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r["frozen_carryover"].to_numpy(dtype=bool)

    rcards: list[list[tuple[int, str, int]]] = []
    for i in range(len(r)):
        k = int(rk[i]) if pd.notna(rk[i]) else 0
        fm = frz_masks[i]
        lst = []
        for s in range(min(5, k)):
            if s < len(fm) and fm[s]:
                continue
            oid = slot_ops[s][i]
            cf = slot_cfs[s][i]
            if isinstance(oid, str) and oid in vis_ops and pd.notna(cf) and float(cf) >= 0.80:
                lst.append((s, oid, int(vis_ops[oid]["tier"])))
        rcards.append(lst)

    # =========================================================================
    # 1. Same-page N-of-a-kind counts (2/3/4/5 of same op on 5-slot clean rolls)
    # =========================================================================
    n_pages_5 = 0
    max_mult_hist = collections.Counter()
    examples_ge4 = []
    for i in range(len(r)):
        if not rcb[i] or rspec[i] or rmut[i] or rfrz[i]:
            continue
        if len(rcards[i]) != 5:
            continue
        n_pages_5 += 1
        cnts = collections.Counter(oid for _, oid, _ in rcards[i])
        mx = max(cnts.values())
        max_mult_hist[mx] += 1
        if mx >= 4 and len(examples_ge4) < 10:
            top_id, top_n = cnts.most_common(1)[0]
            examples_ge4.append((str(rvids[i]), int(rrnd[i]), int(rlv[i]), vis_ops[top_id]["name"], top_n))

    print("=== 1. Same-Page N-of-a-kind (5-slot clean non-frozen rolls) ===")
    print(f"  Total 5-slot clean pages: {n_pages_5:,}")
    for m in [1, 2, 3, 4, 5]:
        c = max_mult_hist[m]
        print(f"  max_same={m}: {c:6d} ({c/max(1,n_pages_5)*100:.4f}%)")

    # =========================================================================
    # 2. Early/Mid/Late & Short-Round Lag-1 Cross-Slot Check
    #    EXACT within-(match, round, shop_level) permutation null (nb >= 3 rolls
    #    in the same block so obs and null ALWAYS share identical blocks & levels!)
    # =========================================================================
    print("\n=== 2. Early/Mid/Late & Short-Round Lag-1 Cross-Slot (Exact Within-Block Null) ===")
    by_vid = collections.defaultdict(list)
    for i, v in enumerate(rvids):
        by_vid[str(v)].append(i)

    def eval_block_lag1(name: str, block_filter, require_plausible_round: bool = False) -> dict:
        match_stats: dict[str, list[float]] = {}
        n_blocks = 0
        for vid, idxs in by_vid.items():
            blocks: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
            for i in idxs:
                if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or len(rcards[i]) < 3:
                    continue
                if require_plausible_round and not rplaus[i]:
                    continue
                blocks[(int(rrnd[i]), int(rlv[i]))].append(i)
            m_obs = 0.0
            m_nul = 0.0
            m_w = 0.0
            for (trnd, lv), b_idxs in blocks.items():
                nb = len(b_idxs)
                raw_rnd = int(rrnd_raw[b_idxs[0]])
                if nb < 3 or not block_filter(raw_rnd, lv, nb):
                    continue
                n_blocks += 1
                # Exact all-pairs cross-slot null inside this (vid, rnd, lv) block
                total_op = collections.Counter()
                slot_op = [collections.Counter() for _ in range(5)]
                total_cards = 0
                slot_cnt = [0] * 5
                roll_op_cnts = []
                roll_slot_maps = []
                for idx in b_idxs:
                    oc = collections.Counter()
                    sm = {}
                    for si, oid, _ in rcards[idx]:
                        oc[oid] += 1
                        sm[si] = oid
                        total_op[oid] += 1
                        slot_op[si][oid] += 1
                        slot_cnt[si] += 1
                    total_cards += len(rcards[idx])
                    roll_op_cnts.append(oc)
                    roll_slot_maps.append(sm)

                all_hits = 0.0
                all_opps = 0.0
                for a in range(nb):
                    oc_a = roll_op_cnts[a]
                    sm_a = roll_slot_maps[a]
                    la = len(sm_a)
                    dot_all = sum(c * (total_op[oid] - c) for oid, c in oc_a.items())
                    dot_same = sum(slot_op[si][oid] - 1 for si, oid in sm_a.items())
                    all_hits += (dot_all - dot_same)
                    opps_all = la * (total_cards - la)
                    opps_same = sum(slot_cnt[si] - 1 for si in sm_a.keys())
                    all_opps += (opps_all - opps_same)
                if all_opps <= 0:
                    continue
                null_rate = all_hits / all_opps

                for a in range(nb - 1):
                    if rseq[b_idxs[a + 1]] - rseq[b_idxs[a]] != 1:
                        continue
                    sm_a = roll_slot_maps[a]
                    sm_b = roll_slot_maps[a + 1]
                    h = o = 0
                    for s1, o1 in sm_a.items():
                        for s2, o2 in sm_b.items():
                            if s1 != s2:
                                o += 1
                                if o1 == o2:
                                    h += 1
                    if o > 0:
                        m_obs += h
                        m_nul += o * null_rate
                        m_w += o
            if m_w > 0:
                match_stats[vid] = [m_obs, m_nul, m_w]

        res = htv.cluster_mean_diff(match_stats, n_boot=1000, seed=20261291)
        res["n_blocks"] = n_blocks
        if "diff_pp" in res:
            print(
                f"  [{name:22s}] blocks={n_blocks:4d} m={res['n_matches']:3d} | obs={res['obs_pct']:.3f}% vs null={res['null_pct']:.3f}% "
                f"| diff={res['diff_pp']:+.3f} pp 95%CI=[{res['ci95_pp'][0]:+.3f},{res['ci95_pp'][1]:+.3f}] p={res['p_two_sided']:.3f}"
            )
        return res

    res_early = eval_block_lag1("Early R1-R5", lambda rnd, lv, nb: rnd <= 5, require_plausible_round=True)
    res_mid = eval_block_lag1("Mid R6-R10", lambda rnd, lv, nb: 6 <= rnd <= 10, require_plausible_round=True)
    res_late = eval_block_lag1("Late R11-R16", lambda rnd, lv, nb: rnd >= 11, require_plausible_round=True)
    res_short = eval_block_lag1("Short rounds (3-5D)", lambda rnd, lv, nb: 3 <= nb <= 5, require_plausible_round=False)
    res_long = eval_block_lag1("Long rounds (>=6D)", lambda rnd, lv, nb: nb >= 6, require_plausible_round=False)

    # =========================================================================
    # 3. PRNG "big number -> small number next" Tier Autocorrelation Check
    #    Uses EXACT within-match permutation null to eliminate BOTH cross-match
    #    Ban confounding AND finite-sample Nickell/Hurwicz lag-1 bias.
    #    Reports BOTH all 5 slots AND slots 0..3 excluding Slot 4 (Miracle slot)
    #    & unflagged same-slot exact op duplicates!
    # =========================================================================
    print("\n=== 3. PRNG Tier-Reversal Check (Exact Within-Match Permutation Null, ZM L5/L6) ===")
    tier_rev = {}
    for target_lv, target_tier in [(5, 5), (6, 6)]:
        def _eval_tier_rev(slots_allowed: set[int], excl_same_slot_dup: bool) -> dict:
            match_stats_t: dict[str, list[float]] = {}
            tot_h_hi = tot_n_hi = tot_h_lo = tot_n_lo = 0.0
            for v, idxs in by_vid.items():
                runs: list[list[list[tuple[int, str, int]]]] = []
                cur_run: list[list[tuple[int, str, int]]] = []
                prev_i = None
                for i in idxs:
                    if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or int(rlv[i]) != target_lv or len(rcards[i]) < 4:
                        if len(cur_run) >= 3:
                            runs.append(cur_run)
                        cur_run = []
                        prev_i = None
                        continue
                    c_filt = [(s, o, tr) for s, o, tr in rcards[i] if s in slots_allowed]
                    if prev_i is not None and int(rrnd[prev_i]) == int(rrnd[i]) and (rseq[i] - rseq[prev_i] == 1):
                        cur_run.append(c_filt)
                    else:
                        if len(cur_run) >= 3:
                            runs.append(cur_run)
                        cur_run = [c_filt]
                    prev_i = i
                if len(cur_run) >= 3:
                    runs.append(cur_run)
                if not runs:
                    continue

                obs_num = obs_den = null_num = null_den = 0.0
                for run in runs:
                    L = len(run)
                    smaps = [{s: (o, tr) for s, o, tr in clist} for clist in run]
                    has_hi = [any(tr == target_tier for _, (_, tr) in sm.items()) for sm in smaps]
                    for t in range(L - 1):
                        prev_sm, cur_sm = smaps[t], smaps[t + 1]
                        if has_hi[t]:
                            for s, (o, tr) in cur_sm.items():
                                if excl_same_slot_dup and prev_sm.get(s) == (o, tr):
                                    continue
                                obs_den += 1.0
                                tot_n_hi += 1.0
                                if tr == target_tier:
                                    obs_num += 1.0
                                    tot_h_hi += 1.0
                        else:
                            for s, (o, tr) in cur_sm.items():
                                if excl_same_slot_dup and prev_sm.get(s) == (o, tr):
                                    continue
                                tot_n_lo += 1.0
                                if tr == target_tier:
                                    tot_h_lo += 1.0
                    for a in range(L):
                        if not has_hi[a]:
                            continue
                        prev_sm = smaps[a]
                        for b in range(L):
                            if a == b:
                                continue
                            for s, (o, tr) in smaps[b].items():
                                if excl_same_slot_dup and prev_sm.get(s) == (o, tr):
                                    continue
                                null_den += 1.0 / L
                                if tr == target_tier:
                                    null_num += 1.0 / L
                if obs_den > 0 and null_den > 0:
                    match_stats_t[v] = [obs_num, (null_num / null_den) * obs_den, obs_den]

            res = htv.cluster_mean_diff(match_stats_t, n_boot=1000, seed=20261295 + target_lv)
            res["raw_pooled_after_hi_pct"] = round(tot_h_hi / max(1.0, tot_n_hi) * 100.0, 3)
            res["raw_pooled_after_0_pct"] = round(tot_h_lo / max(1.0, tot_n_lo) * 100.0, 3)
            return res

        res_all5 = _eval_tier_rev({0, 1, 2, 3, 4}, excl_same_slot_dup=False)
        res_clean03 = _eval_tier_rev({0, 1, 2, 3}, excl_same_slot_dup=True)
        res_all5["slots_0_to_3_excl_miracle_and_dup"] = res_clean03
        tier_rev[f"L{target_lv}_T{target_tier}"] = res_all5
        if "diff_pp" in res_all5:
            print(
                f"  [L{target_lv} -> next T{target_tier} | all 5 slots] obs={res_all5['obs_pct']:.3f}% vs null={res_all5['null_pct']:.3f}% "
                f"| diff={res_all5['diff_pp']:+.3f} pp p={res_all5['p_two_sided']:.3f}"
            )
        if "diff_pp" in res_clean03:
            print(
                f"  [L{target_lv} -> next T{target_tier} | s0..3 clean] obs={res_clean03['obs_pct']:.3f}% vs null={res_clean03['null_pct']:.3f}% "
                f"| diff={res_clean03['diff_pp']:+.3f} pp p={res_clean03['p_two_sided']:.3f}"
            )

    # =========================================================================
    # 4. Official L1..L6 Tier Probabilities (copyWeighted Theory vs Observed ZM)
    # =========================================================================
    print("\n=== 4. L1..L6 Tier Probabilities: Official copyWeighted Theory vs Zero-Miracle Real Data ===")
    cfg = json.load(open(args.data_dir / "config.json", encoding="utf-8"))
    pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
    rng = np.random.default_rng(2026)
    core_b, addon_b = list(gd["core_bonds"]), list(gd["addon_bonds"])
    vis_v311 = gd.get("visible_ops_v311_only") or vis_ops
    vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_v311.items()]
    theo = {lv: np.zeros(6) for lv in range(1, 7)}
    for _ in range(500):
        oc_off = set(rng.choice(core_b, 5, replace=False))
        oa_off = set(rng.choice(addon_b, 5, replace=False))
        t_cop = np.zeros(6)
        for _, tr, oc, oa in vis_list:
            act = (not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True)
            if act:
                t_cop[tr - 1] += pc_4p[tr]
        for lv in range(1, 7):
            sub = t_cop[:lv]
            theo[lv][:lv] += sub / sub.sum()
    for lv in range(1, 7):
        theo[lv] = theo[lv] / 500.0 * 100.0

    obs_t = {lv: np.zeros(6) for lv in range(1, 7)}
    for i in range(len(r)):
        if not rzm[i] or rspec[i] or rmut[i] or rfrz[i]:
            continue
        lv = int(rlv[i])
        if 1 <= lv <= 6:
            for _, _, tr in rcards[i]:
                if 1 <= tr <= lv:
                    obs_t[lv][tr - 1] += 1

    tier_table = {}
    for lv in range(1, 7):
        tot = obs_t[lv].sum()
        obs_pct = obs_t[lv] / max(1, tot) * 100.0
        tier_table[str(lv)] = {
            "n_slots": int(tot),
            "theory_pct": [round(float(x), 2) for x in theo[lv][:lv]],
            "obs_pct": [round(float(x), 2) for x in obs_pct[:lv]],
        }
        t_str = " ".join(f"T{j+1}:{theo[lv][j]:4.1f}%" for j in range(lv))
        o_str = " ".join(f"T{j+1}:{obs_pct[j]:4.1f}%" for j in range(lv))
        print(f"  L{lv} (n={int(tot):6d}) | theory: {t_str}")
        print(f"                  | obs   : {o_str}")

    out = {
        "era": args.era,
        "round_repair_info": round_repair_info,
        "same_page_multiplicity": {
            "n_pages_5slot": n_pages_5,
            "hist": {str(k): int(max_mult_hist[k]) for k in range(1, 6)},
            "examples_ge4": examples_ge4,
        },
        "early_vs_late_lag1": {
            "early_r1_r5": res_early,
            "mid_r6_r10": res_mid,
            "late_r11_r16": res_late,
            "short_rounds_3_5d": res_short,
            "long_rounds_ge6d": res_long,
        },
        "prng_tier_reversal": tier_rev,
        "tier_odds_table": tier_table,
    }
    args.out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {args.out_path}")


if __name__ == "__main__":
    main()
