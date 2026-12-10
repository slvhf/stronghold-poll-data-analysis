#!/usr/bin/env python3
"""
Direct Empirical Test of "Pair-Holding / 卡听" & Dynamic Pool Depletion
using 34,417 confirmed in-page shop purchases (`data/dataset_mega_v3/purchases_clean.parquet`).

Methodology:
  1. Uses exact Mantel-Haenszel stratification by (op_id, shop_level, round_bucket) inside
     exact-Ban-solved matches (Slots 0..3 at L4-L6 to eliminate any Slot-4 Miracle leak),
     comparing each operator strictly against ITSELF at k = 0 in the same shop level & round stage.
  2. Stratifies by recency since last buy (FRESH dr <= 1 round vs STALE dr >= 4 rounds)
     to separate recent purchases from old ones (note: bench sell-back state is not directly observed).
  3. Reports BOTH p_vs_zero_depletion (comparing against RR = 1.0) AND p_vs_theory
     (comparing against a fixed-denominator copy-weighted depletion reference 1 - k_eff/cap,
      conditional on the plug-in exposure-weighted reference; unobserved bench sell-backs and
      total pool inventory variation N/(N-k) are not directly observed).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DS = REPO_ROOT / "data" / "dataset_mega_v3"
DEFAULT_V311 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
DEFAULT_V31 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1"
DEFAULT_OUT = REPO_ROOT / "results" / "purchases_fresh_vs_stale.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv
from audited_exclusions import AUDITED_NON_ORDINARY_ROLL_IDS


def stage_bucket_from_raw_round(raw_rn: int, shop_lv: int) -> int:
    """Assign game-stage bucket ONLY from physically valid observed OCR round (1..25 & lv <= round+1).
    Unanchored / impossible OCR rounds are separated into explicit unknown bucket (-1) instead of
    misclassifying monotonic `true_round_seq` values (which can exceed 20 on unsplit multi-match VODs)."""
    if raw_rn < 1 or raw_rn > 25 or shop_lv > raw_rn + 1:
        return -1
    if raw_rn <= 5:
        return 0
    if raw_rn <= 9:
        return 1
    if raw_rn <= 12:
        return 2
    return 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DS)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_V311)
    ap.add_argument("--v31-data-dir", type=Path, default=DEFAULT_V31)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    gd = htv.build_dual_era_gamedata(args.data_dir, args.v31_data_dir)
    vis_ops = gd["visible_ops"]
    r_raw = pd.read_parquet(args.dataset_dir / "rolls_raw_clean.parquet")
    d_raw = pd.read_parquet(args.dataset_dir / "card_draws_clean.parquet")
    rw_raw = pd.read_parquet(args.dataset_dir / "reward_offers_clean.parquet")
    p_raw = pd.read_parquet(args.dataset_dir / "purchases_clean.parquet")

    r, d, rw = htv.canonicalize_dual_era_tables(r_raw, d_raw, rw_raw, gd)
    r, d, rw, _ = htv.split_multimatch_vods(r, d, rw)
    r, rw, _ = htv.assign_true_round_seq(r, rw)
    r = r.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    vid_bounds: dict[str, list[tuple[float, float, str]]] = collections.defaultdict(list)
    for vid, grp in r.groupby("video_id", sort=False):
        orig = str(vid).split("#")[0]
        vid_bounds[orig].append((float(grp["t_sec"].min()), float(grp["t_sec"].max()), str(vid)))
    for orig in vid_bounds:
        vid_bounds[orig].sort()
    match_era_map = {str(vid): str(grp["patch_era"].iloc[0]) for vid, grp in r.groupby("video_id", sort=False)}

    p = p_raw.copy()
    mapped_vid = []
    for row in p.itertuples(index=False):
        orig = str(row.video_id)
        bnds = vid_bounds.get(orig)
        if not bnds:
            mapped_vid.append(orig)
        elif len(bnds) == 1:
            mapped_vid.append(bnds[0][2])
        else:
            tv = float(row.ts_sec)
            assigned = bnds[-1][2]
            for idx_b, (tlo, thi, mv) in enumerate(bnds):
                cut = 0.5 * (thi + bnds[idx_b + 1][0]) if idx_b + 1 < len(bnds) else float("inf")
                if tv <= cut:
                    assigned = mv
                    break
            mapped_vid.append(assigned)
    p["match_id"] = mapped_vid

    # Era-aware canonical ID resolution: prefer unique op_name, else use patch_era-specific ID table
    name_cnt = collections.Counter(op["name"] for op in vis_ops.values())
    uniq_nm = {op["name"]: cid for cid, op in vis_ops.items() if name_cnt[op["name"]] == 1}
    v31_to_canon = gd.get("v31_to_canon", {})
    vis_v311 = gd.get("visible_ops_v311_only", vis_ops)
    canon_ids = []
    n_name_matched = n_era_fb_v31 = n_era_fb_v311 = n_fb_conflict_or_unmatched = 0
    for row in p.itertuples(index=False):
        nm = "" if pd.isna(row.op_name) else str(row.op_name).strip()
        raw_id = "" if pd.isna(row.op_id) else str(row.op_id).strip()
        if nm in uniq_nm:
            canon_ids.append(uniq_nm[nm])
            n_name_matched += 1
            continue
        era = match_era_map.get(str(row.match_id), "")
        resolved = None
        if era == "v3_1_pre1202":
            cand = v31_to_canon.get(raw_id)
            if cand and (cand in vis_ops) and (vis_ops[cand]["name"] == nm or not nm):
                resolved = cand
                n_era_fb_v31 += 1
        elif era == "v3_1_1_post1202":
            if raw_id in vis_v311 and (vis_v311[raw_id]["name"] == nm or not nm):
                resolved = raw_id
                n_era_fb_v311 += 1
        if resolved is None:
            n_fb_conflict_or_unmatched += 1
        canon_ids.append(resolved)
    p["op_id_canon"] = canon_ids
    p = p[p["op_id_canon"].isin(vis_ops) & (~p["is_diy"].astype(bool))].copy()

    ban_map = htv.solve_exact_match_bans(d, gd)

    round_ivs = {}
    for vid, grp in r.groupby("video_id", sort=False):
        ivs = [(float(rg["t_sec"].min()), float(rg["t_sec"].max()), int(trv)) for trv, rg in grp.groupby("true_round_seq")]
        ivs.sort()
        round_ivs[str(vid)] = ivs

    buys_by_match: dict[str, list[tuple[float, int, str]]] = collections.defaultdict(list)
    n_time_aligned = 0
    n_missing_round_ivs = 0
    for row in p.sort_values("ts_sec").itertuples(index=False):
        mid = str(row.match_id)
        tv = float(row.ts_sec)
        ivs = round_ivs.get(mid)
        if not ivs:
            n_missing_round_ivs += 1
            continue
        tr_b = ivs[-1][2]
        for idx_i, (lo, hi, trv) in enumerate(ivs):
            cut = 0.5 * (hi + ivs[idx_i + 1][0]) if idx_i + 1 < len(ivs) else float("inf")
            if tv <= cut:
                tr_b = trv
                break
        buys_by_match[mid].append((tv, tr_b, row.op_id_canon))
        n_time_aligned += 1

    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rlv = r["shop_level"].to_numpy()
    rt = r["t_sec"].to_numpy(dtype=float)
    rrnd = r["true_round_seq"].to_numpy()
    rraw_rnd = pd.to_numeric(r["round"], errors="coerce").fillna(-1).to_numpy(dtype=int)
    rzm = r["is_zero_mira_strict_roll"].to_numpy(dtype=bool)
    rspec = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r["frozen_carryover"].to_numpy(dtype=bool)
    rcrid = r["clean_roll_id"].astype(str).to_numpy() if "clean_roll_id" in r.columns else None
    n_excl_audited_exposure = 0

    caps_4p = {1: 24, 2: 28, 3: 36, 4: 32, 5: 16, 6: 10}
    states = ["k0", "k1_all", "k2_all", "k3_all", "k1_fresh", "k1_stale", "k2_fresh", "k2_stale", "k3_fresh", "k3_stale"]
    strata = {
        tr: collections.defaultdict(lambda: {st: collections.defaultdict(lambda: [0.0, 0.0, 0.0]) for st in states})
        for tr in range(1, 7)
    }
    n_rolls_entered = 0
    n_rolls_phys_valid_stage = 0
    n_rolls_unknown_stage = 0
    n_rolls_tr_gt_20 = 0
    matches_tr_gt_20: set[str] = set()

    for vid, grp in r.groupby("video_id", sort=False):
        vid = str(vid)
        bm = ban_map.get(vid)
        if not bm or not bm["core_exact"]:
            continue
        ops_by_t = collections.defaultdict(list)
        for oid in sorted(bm["active_core_ops"]):
            ops_by_t[int(vis_ops[oid]["tier"])].append(oid)

        buys = buys_by_match.get(vid, [])
        b_ptr = 0
        cum_b: collections.Counter[str] = collections.Counter()
        last_buy_rnd: dict[str, int] = {}

        for idx in grp.index.to_numpy():
            ti = rt[idx]
            cur_r = int(rrnd[idx])
            while b_ptr < len(buys) and buys[b_ptr][0] < ti - 0.5:
                _, b_rnd, b_op = buys[b_ptr]
                cum_b[b_op] += 1
                last_buy_rnd[b_op] = b_rnd
                b_ptr += 1

            if not rzm[idx] or rfrz[idx] or rmut[idx] or rspec[idx]:
                continue
            if rcrid is not None and rcrid[idx] in AUDITED_NON_ORDINARY_ROLL_IDS:
                n_excl_audited_exposure += 1
                continue
            lv = int(rlv[idx])
            if lv < 1 or lv > 6:
                continue
            k_sl = int(rk[idx]) if pd.notna(rk[idx]) else 0
            max_s = min(4 if lv >= 4 else 5, k_sl)
            fm = frz_masks[idx]
            shown = [
                slot_ops[s][idx]
                for s in range(max_s)
                if not (s < len(fm) and fm[s])
                and isinstance(slot_ops[s][idx], str)
                and slot_ops[s][idx] in vis_ops
                and pd.notna(slot_cfs[s][idx])
                and float(slot_cfs[s][idx]) >= 0.80
            ]
            n_sl = len(shown)
            if n_sl < 3:
                continue
            sc = collections.Counter(shown)
            rb = stage_bucket_from_raw_round(int(rraw_rnd[idx]), lv)
            n_rolls_entered += 1
            if rb >= 0:
                n_rolls_phys_valid_stage += 1
            else:
                n_rolls_unknown_stage += 1
            if cur_r > 20:
                n_rolls_tr_gt_20 += 1
                matches_tr_gt_20.add(vid)

            for tr in range(1, lv + 1):
                for oid in ops_by_t[tr]:
                    k = cum_b.get(oid, 0)
                    h = sc.get(oid, 0)
                    cell_map = strata[tr][(oid, lv, rb)]
                    if k == 0:
                        cell = cell_map["k0"][vid]
                        cell[0] += h
                        cell[1] += n_sl
                    else:
                        kb = min(3, k)
                        k_eff = min(k, caps_4p[tr])
                        cell_all = cell_map[f"k{kb}_all"][vid]
                        cell_all[0] += h
                        cell_all[1] += n_sl
                        cell_all[2] += k_eff * n_sl
                        dr = cur_r - last_buy_rnd[oid]
                        if dr <= 1:
                            cell_f = cell_map[f"k{kb}_fresh"][vid]
                            cell_f[0] += h
                            cell_f[1] += n_sl
                            cell_f[2] += k_eff * n_sl
                        elif dr >= 4:
                            cell_s = cell_map[f"k{kb}_stale"][vid]
                            cell_s[0] += h
                            cell_s[1] += n_sl
                            cell_s[2] += k_eff * n_sl

    def eval_mh(tr_list: list[int], st_t: str, st_c: str = "k0", theo_k: int | None = None, seed: int = 42, excl_unknown_stage: bool = False) -> dict | None:
        valid = []
        all_v: set[str] = set()
        for tr in tr_list:
            for (_, _, rb_k), kd in strata[tr].items():
                if excl_unknown_stage and rb_k < 0:
                    continue
                m1, m0 = kd[st_t], kd[st_c]
                n1 = sum(v[1] for v in m1.values())
                n0 = sum(v[1] for v in m0.values())
                if n1 >= 20 and n0 >= 50:
                    valid.append((tr, m1, m0))
                    all_v |= set(m1.keys()) | set(m0.keys())
        if not valid:
            return None
        vlist = sorted(all_v)
        v2i = {v: i for i, v in enumerate(vlist)}
        G = len(vlist)
        num_rr = den_rr = theo_num = theo_den = tot_h1 = tot_n1 = tot_k_n1 = 0.0
        packed = []
        for tr, m1, m0 in valid:
            h1 = sum(v[0] for v in m1.values())
            n1 = sum(v[1] for v in m1.values())
            ks1 = sum(v[2] for v in m1.values())
            h0 = sum(v[0] for v in m0.values())
            n0 = sum(v[1] for v in m0.values())
            num_rr += h1 * n0 / (n1 + n0)
            den_rr += h0 * n1 / (n1 + n0)
            if theo_k is not None:
                # Exposure-weighted actual k_eff in this stratum (handles k>=3 exact mix instead of fixed k=3!)
                k_bar = (ks1 / n1) if n1 > 0 else float(theo_k)
                theo_num += max(0.0, 1.0 - k_bar / caps_4p[tr]) * (h0 * n1 / (n1 + n0))
                theo_den += h0 * n1 / (n1 + n0)
            tot_h1 += h1
            tot_n1 += n1
            tot_k_n1 += ks1
            packed.append((
                np.array([v2i[k] for k in m1], dtype=np.int32),
                np.array([v[0] for v in m1.values()], dtype=np.float64),
                np.array([v[1] for v in m1.values()], dtype=np.float64),
                np.array([v2i[k] for k in m0], dtype=np.int32),
                np.array([v[0] for v in m0.values()], dtype=np.float64),
                np.array([v[1] for v in m0.values()], dtype=np.float64),
            ))
        mean_actual_k = round(tot_k_n1 / tot_n1, 3) if tot_n1 > 0 else None
        if den_rr <= 0.0:
            return {
                "n_matches": G,
                "n_strata": len(valid),
                "hits": int(tot_h1),
                "slot_opps": int(tot_n1),
                "mean_actual_k": mean_actual_k,
                "rr": None,
                "pct_change": None,
                "ci95_pct_change": None,
                "se_pct": None,
                "theory_copyweighted_pct_change": None,
                "p_vs_theory": None,
                "p_vs_zero_depletion": None,
                "degenerate_zero_hits": bool(tot_h1 == 0),
                "inference_status": "zero_denominator_not_inferable",
            }
        rr = num_rr / den_rr
        theo_rr = (theo_num / theo_den) if (theo_k is not None and theo_den > 0.0) else 1.0
        rng = np.random.default_rng(seed)
        brr = []
        for _ in range(300):
            mult = rng.multinomial(G, np.full(G, 1.0 / G))
            bn = bd = 0.0
            for i1, h1a, n1a, i0, h0a, n0a in packed:
                bh1 = float(np.dot(mult[i1], h1a))
                bn1 = float(np.dot(mult[i1], n1a))
                bh0 = float(np.dot(mult[i0], h0a))
                bn0 = float(np.dot(mult[i0], n0a))
                if bn1 > 0 and bn0 > 0:
                    bn += bh1 * bn0 / (bn1 + bn0)
                    bd += bh0 * bn1 / (bn1 + bn0)
            if bd > 0:
                brr.append(bn / bd)
        brr_arr = np.array(brr)
        se = float(np.std(brr_arr, ddof=1)) if len(brr_arr) > 1 else 0.0
        status = "ok"
        if tot_h1 == 0:
            status = "zero_hits_not_inferable"
        elif len(brr_arr) < 20:
            status = "insufficient_bootstrap_not_inferable"
        elif not math.isfinite(se) or se < 1e-12:
            status = "degenerate_se_not_inferable"
        if status != "ok":
            return {
                "n_matches": G,
                "n_strata": len(valid),
                "hits": int(tot_h1),
                "slot_opps": int(tot_n1),
                "mean_actual_k": mean_actual_k,
                "rr": round(rr, 4),
                "pct_change": round((rr - 1.0) * 100.0, 2),
                "ci95_pct_change": None,
                "se_pct": None,
                "theory_copyweighted_pct_change": round((theo_rr - 1.0) * 100.0, 2),
                "p_vs_theory": None,
                "p_vs_zero_depletion": None,
                "degenerate_zero_hits": bool(tot_h1 == 0),
                "inference_status": status,
            }
        ci = [float(np.percentile(brr_arr, 2.5)), float(np.percentile(brr_arr, 97.5))]
        return {
            "n_matches": G,
            "n_strata": len(valid),
            "hits": int(tot_h1),
            "slot_opps": int(tot_n1),
            "mean_actual_k": mean_actual_k,
            "rr": round(rr, 4),
            "pct_change": round((rr - 1.0) * 100.0, 2),
            "ci95_pct_change": [round((ci[0] - 1.0) * 100.0, 2), round((ci[1] - 1.0) * 100.0, 2)],
            "se_pct": round(se * 100.0, 2),
            "theory_copyweighted_pct_change": round((theo_rr - 1.0) * 100.0, 2),
            "p_vs_theory": float(2.0 * stats.norm.sf(abs((rr - theo_rr) / se))),
            "p_vs_zero_depletion": float(2.0 * stats.norm.sf(abs((rr - 1.0) / se))),
            "degenerate_zero_hits": False,
            "inference_status": "ok",
        }

    out = {
        "n_purchases_aligned": int(len(p)),
        "n_purchases_id_aligned": int(len(p)),
        "n_purchases_time_aligned": int(n_time_aligned),
        "n_purchases_missing_round_intervals": int(n_missing_round_ivs),
        "purchase_id_resolution_audit": {
            "n_raw_purchases": int(len(p_raw)),
            "n_unique_name_matched": n_name_matched,
            "n_era_fallback_v31": n_era_fb_v31,
            "n_era_fallback_v311": n_era_fb_v311,
            "n_fallback_conflict_or_unmatched": n_fb_conflict_or_unmatched,
        },
        "n_matches_with_purchases": int(p["match_id"].nunique()),
        "n_ban_solved_matches": int(len(ban_map)),
        "stage_bucketing_qc": {
            "n_clean_rolls_entered": n_rolls_entered,
            "n_excluded_audited_non_ordinary_exposure_rolls": n_excl_audited_exposure,
            "n_rolls_phys_valid_stage": n_rolls_phys_valid_stage,
            "n_rolls_unknown_stage_bucket": n_rolls_unknown_stage,
            "n_rolls_true_round_seq_gt_20": n_rolls_tr_gt_20,
            "n_matches_true_round_seq_gt_20": len(matches_tr_gt_20),
            "stage_rule": "MH stage bucket uses physically valid observed OCR round (1..25 & lv <= round+1), with unanchored/invalid rounds isolated in bucket -1; monotonic true_round_seq is used strictly for within-match recency dr.",
        },
        "comparison_note": (
            "Each recency stratum (all, fresh dr<=1, stale dr>=4) is compared separately against k=0 "
            "(unbought baseline within the same (op, shop_level, valid_stage_bucket) stratum; NOT a direct fresh-vs-stale hypothesis test). "
            "Theoretical depletion reference uses exposure-weighted actual k_eff (capped at 4P pool copy cap) including exact k>=3 mix, "
            "and p_vs_theory is conditional on the plug-in sample-weighted reference."
        ),
        "groups": {},
    }
    for glbl, tlist in [("T1_T4", [1, 2, 3, 4]), ("T3_T4", [3, 4]), ("T5_T6", [5, 6])]:
        grp_res = {}
        for st_name, tk in [
            ("k1_all", 1), ("k2_all", 2), ("k3_all", 3),
            ("k1_fresh", 1), ("k1_stale", 1),
            ("k2_fresh", 2), ("k2_stale", 2),
            ("k3_fresh", 3), ("k3_stale", 3),
        ]:
            grp_res[st_name] = eval_mh(tlist, st_name, "k0", theo_k=tk, seed=2026 + len(st_name) * 7 + tlist[0])
        out["groups"][glbl] = grp_res
    out["sensitivity_excl_unknown_stage"] = {
        "T1_T4_k2_fresh": eval_mh([1, 2, 3, 4], "k2_fresh", "k0", theo_k=2, seed=2026 + 8 * 7 + 1, excl_unknown_stage=True),
        "T1_T4_k1_fresh": eval_mh([1, 2, 3, 4], "k1_fresh", "k0", theo_k=1, seed=2026 + 8 * 7 + 1, excl_unknown_stage=True),
    }

    args.out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {args.out_path}")
    for glbl in ("T1_T4", "T5_T6"):
        def _fmt_cell(c):
            if not c or c.get("pct_change") is None:
                return "N/A"
            if c.get("inference_status") != "ok":
                return f"{c.get('hits', 0)}/{c.get('slot_opps', 0)} ({c.get('inference_status')})"
            return f"{c['pct_change']:+.1f}% (p_theo={c['p_vs_theory']})"
        print(f"  [{glbl}] k1_fresh={_fmt_cell(out['groups'][glbl]['k1_fresh'])} | k2_fresh={_fmt_cell(out['groups'][glbl]['k2_fresh'])} | k3_fresh={_fmt_cell(out['groups'][glbl]['k3_fresh'])} | k3_stale={_fmt_cell(out['groups'][glbl]['k3_stale'])}")


if __name__ == "__main__":
    main()
