#!/usr/bin/env python3
"""
Verify n=10 time-adjacent qualified 5-slot refreshes P(x times) WITHIN A SINGLE RECONSTRUCTED TRUE ROUND
(strictly requiring `htv.assign_true_round_seq`; note: non-qualified/filtered pages are skipped before sliding
the 10-page window, and groups require >=14 qualified 5-slot pages).
Weighting & inference: windows are averaged within each qualified (match, round, level) sequence, all qualified
sequences receive equal weight in the point estimate, and SEs are clustered at the match (`video_id`) level (N_PERM = 150).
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


def run_single_true_round_n10(label: str, rolls: pd.DataFrame, gd_311: dict, gd_31: dict) -> dict:
    vis_311 = gd_311["visible_ops"]
    vis_31 = gd_31["visible_ops"]
    id2n_311 = {c: op["name"] for c, op in vis_311.items()}
    id2n_31 = {c: op["name"] for c, op in vis_31.items()}
    valid_names = set(id2n_311.values()) | set(id2n_31.values())

    if not hasattr(htv, "assign_true_round_seq"):
        raise RuntimeError("htv.assign_true_round_seq is required; refusing fallback to raw OCR round")
    r = htv.assign_true_round_seq(rolls, pd.DataFrame())[0]
    tr_col = "true_round_seq"
    r = r.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)
    r_ids = r["clean_roll_id"].astype(str).to_numpy()

    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_names = [r[f"slot{i}_op_name"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rcb = r["is_clean_baseline_roll"].to_numpy(dtype=bool)
    rspec = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r["frozen_carryover"].to_numpy(dtype=bool)
    rera = r["patch_era"].astype(str).to_numpy()

    # Exact untouched 4P theory for L4..L6
    cfg = json.load(open(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1" / "config.json", encoding="utf-8"))
    pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
    core_b, addon_b = list(gd_311["core_bonds"]), list(gd_311["addon_bonds"])
    vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_311.items()]

    # Group strictly by (video_id, true_round_seq, shop_level) for L4..L6 with >= 14 clean 5-slot rolls!
    seqs = []
    lv_w = collections.Counter()
    n_excl_audited = 0
    for (vid, tr_s, lv), grp in r.groupby(["video_id", tr_col, "shop_level"], sort=False):
        lv_i = int(lv)
        if lv_i < 4 or lv_i > 6:
            continue
        seq_rolls = []
        for idx in grp.index.to_numpy():
            if not rcb[idx] or rspec[idx] or rmut[idx] or rfrz[idx]:
                continue
            if r_ids[idx] in AUDITED_NON_ORDINARY_ROLL_IDS:
                n_excl_audited += 1
                continue
            k = int(rk[idx]) if pd.notna(rk[idx]) else 0
            fm = frz_masks[idx]
            id_map = id2n_31 if rera[idx] == "v3_1_pre1202" else id2n_311
            pmap = {}
            for si in range(min(5, k)):
                if si < len(fm) and fm[si]:
                    continue
                cf = slot_cfs[si][idx]
                if pd.isna(cf) or float(cf) < 0.80:
                    continue
                nm = slot_names[si][idx]
                oid = slot_ops[si][idx]
                canon = nm if (isinstance(nm, str) and nm in valid_names) else (id_map.get(oid) if isinstance(oid, str) else None)
                if canon:
                    pmap[si] = canon
            if len(pmap) == 5:
                seq_rolls.append(list(pmap.values()))
        if len(seq_rolls) >= 14:
            seqs.append((str(vid), lv_i, seq_rolls))
            lv_w[lv_i] += 1

    # Theory for L4..L6
    rng_th = np.random.default_rng(77710)
    K_by_lv, th_c_lv, th_m_lv = {}, {}, {}
    for lv_t in [4, 5, 6]:
        if lv_w[lv_t] == 0:
            continue
        ks = 0.0; ch = np.zeros(6); mh = np.zeros(6); nt = 0
        for _ in range(300):
            oc_off = set(rng_th.choice(core_b, 5, replace=False))
            oa_off = set(rng_th.choice(addon_b, 5, replace=False))
            act = [pc_4p[tr] for _, tr, oc, oa in vis_list if tr <= lv_t and ((not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True))]
            K = len(act); ks += K
            pool_ids = np.repeat(np.arange(K), act)
            N_c = len(pool_ids)
            for _t in range(25):
                cnts = np.zeros(K, dtype=np.int32)
                for _r in range(10):
                    for pk in pool_ids[rng_th.choice(N_c, size=5, replace=False)]:
                        cnts[pk] += 1
                mh[min(int(cnts.max()), 6) - 1] += 1
                for x in range(5):
                    ch[x] += float(np.sum(cnts == x)) / K
                ch[5] += float(np.sum(cnts >= 5)) / K
                nt += 1
        K_by_lv[lv_t] = ks / 300
        th_c_lv[lv_t] = ch / nt
        th_m_lv[lv_t] = mh / nt

    rng = np.random.default_rng(20261211)
    obs_c = np.zeros((len(seqs), 6)); shuf_c = np.zeros((len(seqs), 6))
    obs_m = np.zeros((len(seqs), 6)); shuf_m = np.zeros((len(seqs), 6))
    for si, (vid, lv_i, seq_rolls) in enumerate(seqs):
        L = len(seq_rolls); K_lv = K_by_lv[lv_i]
        starts = list(range(0, L - 10 + 1, max(1, (L - 10) // 10)))
        for st in starts:
            cnt = collections.Counter(o for r0 in seq_rolls[st:st + 10] for o in r0)
            obs_m[si, min(max(cnt.values()), 6) - 1] += 1.0
            k_win = max(K_lv, float(len(cnt)))
            for v in cnt.values():
                obs_c[si, min(v, 5)] += 1.0 / k_win
            obs_c[si, 0] += (k_win - len(cnt)) / k_win
        obs_m[si] /= len(starts); obs_c[si] /= len(starts)

        for _ in range(150):
            idxs = rng.choice(L, size=10, replace=False)
            cnt = collections.Counter(o for i0 in idxs for o in seq_rolls[i0])
            shuf_m[si, min(max(cnt.values()), 6) - 1] += 1.0
            k_win = max(K_lv, float(len(cnt)))
            for v in cnt.values():
                shuf_c[si, min(v, 5)] += 1.0 / k_win
            shuf_c[si, 0] += (k_win - len(cnt)) / k_win
        shuf_m[si] /= 150; shuf_c[si] /= 150

    if not seqs:
        return {
            "n_rolls_window": 10,
            "min_qualified_pages": 14,
            "sequence_grouping_key": "(video_id, true_round_seq, shop_level)",
            "n_sequences": 0,
            "n_matches": 0,
            "n_permutations": 150,
            "window_definition": "time-adjacent 10 qualified 5-slot pages within a single reconstructed round (>=14 qualified pages; filtered pages skipped)",
            "denominator_note": "per-window K_win = max(mean_active_K(shop_level), observed_distinct_cards_in_window) so all 6 mutually exclusive bins sum identically to 100%",
            "level_mix": {},
            "per_active_card_prob": [],
            "max_card_exact_prob": [],
        }

    tot_s = len(seqs)
    th_c = sum(th_c_lv[lv] * lv_w[lv] for lv in lv_w) / tot_s
    th_m = sum(th_m_lv[lv] * lv_w[lv] for lv in lv_w) / tot_s

    match_to_idxs: dict[str, list[int]] = collections.defaultdict(list)
    for si, (vid, _, _) in enumerate(seqs):
        match_to_idxs[vid].append(si)
    match_keys = sorted(match_to_idxs.keys())
    G_matches = len(match_keys)

    def build_rows(obs_a, shuf_a, th_a, labels, fmt_w: int = 3):
        rows = []
        for j, lb in enumerate(labels):
            o = float(obs_a[:, j].mean() * 100.0)
            s = float(shuf_a[:, j].mean() * 100.0)
            t = float(th_a[j] * 100.0)
            d_seq = (obs_a[:, j] - shuf_a[:, j]) * 100.0
            diff = float(d_seq.mean())
            if G_matches >= 2:
                c_res = np.array([float(np.sum(d_seq[match_to_idxs[mk]] - diff)) for mk in match_keys], dtype=np.float64)
                se_mc = math.sqrt(float(np.sum(c_res ** 2)) / (len(seqs) ** 2) * (G_matches / (G_matches - 1)))
                p_mc = float(2.0 * stats.t.sf(abs(diff / se_mc), df=G_matches - 1)) if se_mc > 1e-12 else None
            else:
                se_mc = None
                p_mc = None
            p_str = f"{p_mc:.4f}" if p_mc is not None else "None"
            print(f"    {lb:4s}: Obs={o:6.{fmt_w}f}% | Shuf={s:6.{fmt_w}f}% | Theory={t:6.{fmt_w}f}% | diff={diff:+.3f}pp (p_mc={p_str})")
            rows.append({
                "x_label": lb,
                "obs_pct": round(o, 3),
                "shuf_pct": round(s, 3),
                "theory_pct": round(t, 3),
                "diff_obs_vs_shuf_pp": round(diff, 3),
                "se_pp": round(se_mc, 4) if se_mc is not None else None,
                "p_obs_vs_shuf": p_mc,
                "se_method": "match_clustered_t",
            })
        return rows

    print(f"\n=== TRUE SINGLE-ROUND n=10 (L4-6, >=14 qualified 5-slot pages): {label} (seqs={len(seqs)}, matches={G_matches}, lv={dict(sorted(lv_w.items()))}) ===")
    print("  Per-active-card P(x times in 10 pages):")
    rows_c = build_rows(obs_c, shuf_c, th_c, ["0次", "1次", "2次", "3次", "4次", "≥5次"], fmt_w=3)
    print("  Window MAX card P(max == x in 10 pages):")
    rows_m = build_rows(obs_m, shuf_m, th_m, ["1次", "2次", "3次", "4次", "5次", "≥6次"], fmt_w=2)
    return {
        "n_rolls_window": 10,
        "min_qualified_pages": 14,
        "sequence_grouping_key": "(video_id, true_round_seq, shop_level)",
        "n_sequences": len(seqs),
        "n_matches": G_matches,
        "n_excluded_audited_non_ordinary_rolls": n_excl_audited,
        "n_permutations": 150,
        "window_definition": "time-adjacent 10 qualified 5-slot pages within a single reconstructed round (>=14 qualified pages; filtered pages skipped)",
        "denominator_note": "per-window K_win = max(mean_active_K(shop_level), observed_distinct_cards_in_window) so all 6 mutually exclusive bins sum identically to 100%",
        "weighting_note": "equal weight per qualified (match, round, level) sequence (windows averaged within sequence); SE clustered at match (video_id) level",
        "level_mix": dict(sorted(lv_w.items())),
        "per_active_card_prob": rows_c,
        "max_card_exact_prob": rows_m,
    }


def main():
    gd_311 = htv.load_v311_gamedata(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1")
    gd_31 = htv.load_v311_gamedata(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1")
    rolls = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "card_draws_clean.parquet")
    rewards = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "reward_offers_clean.parquet")
    rolls, draws, rewards, _ = htv.split_multimatch_vods(rolls, draws, rewards)
    r_all = run_single_true_round_n10("ALL", rolls, gd_311, gd_31)
    r_post = run_single_true_round_n10("POST_1202", rolls[rolls["patch_era"].astype(str) == "v3_1_1_post1202"].reset_index(drop=True), gd_311, gd_31)
    p = REPO_ROOT / "results" / "n_roll_x_prob.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["all"]["n10_single_true_round_L4_L6"] = r_all
    obj["post_1202"]["n10_single_true_round_L4_L6"] = r_post
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[UPDATED]", p)


if __name__ == "__main__":
    main()
