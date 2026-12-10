#!/usr/bin/env python3
"""
6x6 Lower-Triangular Matrix:
  Shop Level L (1..6)  x  Card Tier t (1..L)

Compares observed within-match same-round vs next-round cross-slot repeat rate differences
against a simplified reference model:
  "At Shop Level L, every round independently excludes 1 equal-weight operator from a fixed
   v3.1.1 random 5+5 Ban average tier active pool K_t (pred = 100 / [K_t * (K_t - 1)])."

Methodology (aligned with canonical 378fb93+ pipeline):
  - Uses canonicalize_dual_era_tables + split_multimatch_vods + assign_true_round_seq.
  - Within-match paired comparison: only matches contributing BOTH same-true-round (|dr|=0,
    distinct rolls) and adjacent-true-round (|dr|=1) same-Shop-Level L, same-Tier t, cross-slot
    (s1 != s2) pairs enter cell (L, t), aggregated via opportunity-weighted ratio-of-sums.
  - Excludes Slot 4 at L5/L6 (Miracle-clean Slots 0..3) to remove leaked Miracle Slot-4 concentration.
  - Cell-level SEs use max(match-clustered delta-method SE, match-block bootstrap SE); full-matrix
    joint inference uses simultaneous match-block bootstrap (B=500) across all tested cells plus
    Holm-Bonferroni 5% adjustment across the 21 cells per era.
  - Attaches H4 triple-merge reward Tier-6 summary from v5_canonical_p_audit.json strictly as a
    descriptive reference (uncalibrated for within-round exact-frozenset dedup).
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


def compute_official_kt_and_shares(gd_dual: dict) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    cfg = json.load(open(REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1" / "config.json", encoding="utf-8"))
    pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
    core_b, addon_b = list(gd_dual["core_bonds"]), list(gd_dual["addon_bonds"])
    vis_v311 = gd_dual.get("visible_ops_v311_only") or gd_dual["visible_ops"]
    vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_v311.items()]

    rng = np.random.default_rng(20261211)
    k_acc = {t: 0.0 for t in range(1, 7)}
    n_acc = {lv: 0.0 for lv in range(1, 7)}
    N_SIM = 1000
    for _ in range(N_SIM):
        oc_off = set(rng.choice(core_b, 5, replace=False))
        oa_off = set(rng.choice(addon_b, 5, replace=False))
        t_cnt = collections.Counter()
        for _, tr, oc, oa in vis_list:
            act = (not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True)
            if act:
                t_cnt[tr] += 1
        for t in range(1, 7):
            k_acc[t] += t_cnt[t]
        for lv in range(1, 7):
            n_acc[lv] += sum(t_cnt[t] * pc_4p[t] for t in range(1, lv + 1))

    kt_mean = {t: k_acc[t] / N_SIM for t in range(1, 7)}
    copy_frac = {}
    for lv in range(1, 7):
        nl = n_acc[lv] / N_SIM
        for t in range(1, lv + 1):
            copy_frac[(lv, t)] = pc_4p[t] / nl
    return kt_mean, copy_frac


def run_6x6(label: str, rolls: pd.DataFrame, gd_dual: dict, kt_mean: dict[int, float], copy_frac: dict[tuple[int, int], float]) -> dict:
    r = rolls.copy()
    # Fix P0-3: pass full dual-era gamedata so all 13 shifted v3_1 IDs + v3_1 凯瑟琳 canonicalize cleanly!
    r, _, _ = htv.canonicalize_dual_era_tables(r, pd.DataFrame(), pd.DataFrame(), gd_dual)
    r = htv.assign_true_round_seq(r, pd.DataFrame())[0]
    r = r.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    vis_all = gd_dual["visible_ops"]
    name_to_tier = {op["name"]: int(op["tier"]) for op in vis_all.values()}

    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_names = [r[f"slot{i}_op_name"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rvids = r["video_id"].to_numpy()
    rtr = r["true_round_seq"].to_numpy()
    rlv = r["shop_level"].to_numpy()
    rcb = r["is_clean_baseline_roll"].to_numpy(dtype=bool)
    rspec = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r["frozen_carryover"].to_numpy(dtype=bool)

    rcards = []
    for i in range(len(r)):
        k = int(rk[i]) if pd.notna(rk[i]) else 0
        lv_i = int(rlv[i]) if pd.notna(rlv[i]) else 0
        fm = frz_masks[i]
        # Exclude Slot 4 at L5/L6 to remove leaked 100-stack Miracle right-slot concentration
        max_s = min(4 if lv_i >= 5 else 5, k)
        lst = []
        for s in range(max_s):
            if s < len(fm) and fm[s]:
                continue
            cf = slot_cfs[s][i]
            if pd.isna(cf) or float(cf) < 0.80:
                continue
            oid = slot_ops[s][i]
            nm = slot_names[s][i]
            if isinstance(oid, str) and oid in vis_all:
                lst.append((s, vis_all[oid]["name"], int(vis_all[oid]["tier"])))
            elif isinstance(nm, str) and nm in name_to_tier:
                lst.append((s, nm, name_to_tier[nm]))
        rcards.append(lst)

    r_ids = r["clean_roll_id"].astype(str).to_numpy()
    by_vid = collections.defaultdict(list)
    n_excl_audited = 0
    for i, v in enumerate(rvids):
        if rcb[i] and not rspec[i] and not rmut[i] and not rfrz[i] and len(rcards[i]) >= 3:
            if r_ids[i] in AUDITED_NON_ORDINARY_ROLL_IDS:
                n_excl_audited += 1
                continue
            by_vid[str(v)].append(i)

    # All same-true-round (distinct rolls, s1 != s2) vs adjacent-true-round (|dr|=1, s1 != s2) pairs
    acc = {(L, t): (collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float))
           for L in range(1, 7) for t in range(1, L + 1)}

    for v, clean in by_vid.items():
        by_lv_tr = collections.defaultdict(list)
        for idx in clean:
            lv1 = int(rlv[idx])
            if 1 <= lv1 <= 6:
                by_lv_tr[(lv1, int(rtr[idx]))].append(idx)
        for lv in range(1, 7):
            trs = sorted(tr for (l_, tr) in by_lv_tr if l_ == lv)
            tr_set = set(trs)
            for tr in trs:
                rolls_r = by_lv_tr[(lv, tr)]
                nr = len(rolls_r)
                for a in range(nr):
                    c1 = rcards[rolls_r[a]]
                    for b in range(a + 1, nr):
                        c2 = rcards[rolls_r[b]]
                        for s1, op1, t1 in c1:
                            if t1 > lv:
                                continue
                            y1m, n1m, _, _ = acc[(lv, t1)]
                            for s2, op2, t2 in c2:
                                if s1 != s2 and t2 == t1:
                                    n1m[v] += 1.0
                                    if op1 == op2:
                                        y1m[v] += 1.0
                if (tr + 1) in tr_set:
                    rolls_n = by_lv_tr[(lv, tr + 1)]
                    for i1 in rolls_r:
                        c1 = rcards[i1]
                        for i2 in rolls_n:
                            c2 = rcards[i2]
                            for s1, op1, t1 in c1:
                                if t1 > lv:
                                    continue
                                _, _, y2m, n2m = acc[(lv, t1)]
                                for s2, op2, t2 in c2:
                                    if s1 != s2 and t2 == t1:
                                        n2m[v] += 1.0
                                        if op1 == op2:
                                            y2m[v] += 1.0

    matrix = {}
    raw_cell: dict[tuple[int, int], tuple[float, float, float]] = {}
    for L in range(1, 7):
        row_out = {}
        for t in range(1, 7):
            if t > L:
                row_out[f"T{t}"] = None
                continue
            y1m, n1m, y2m, n2m = acc[(L, t)]
            # Strict within-match pairing: require match to contribute BOTH same-round & next-round pairs
            both_v = [v for v in n1m if n1m[v] > 0 and n2m.get(v, 0) > 0]
            py1 = {v: y1m[v] for v in both_v}
            pn1 = {v: n1m[v] for v in both_v}
            py2 = {v: y2m[v] for v in both_v}
            pn2 = {v: n2m[v] for v in both_v}
            N1 = int(sum(pn1.values()))
            N2 = int(sum(pn2.values()))
            kt = kt_mean[t]
            pred_excl1_pp = 100.0 / (kt * (kt - 1.0))
            if len(both_v) < 10 or N1 < 30 or N2 < 30:
                row_out[f"T{t}"] = {
                    "status": "low_n",
                    "n_matches": len(both_v),
                    "N_same": N1,
                    "N_next": N2,
                    "K_t_theory": round(kt, 2),
                    "pred_excl1_pp": round(pred_excl1_pp, 3),
                    "pool_copy_share_pct": round(copy_frac[(L, t)] * 100.0, 2),
                }
                continue
            res = htv.cluster_ratio_diff(py1, pn1, py2, pn2, n_boot=500, seed=20261200 + L * 10 + t)
            diff = float(res["diff_pp"])
            se = float(res["se_used_pp"])
            if not math.isfinite(se) or se <= 1e-12:
                row_out[f"T{t}"] = {
                    "status": "degenerate_se",
                    "n_matches": int(len(both_v)),
                    "N_same": N1,
                    "N_next": N2,
                    "diff_pp": round(diff, 3),
                    "se_pp": None,
                    "K_t_theory": round(kt, 2),
                    "pred_excl1_pp": round(pred_excl1_pp, 3),
                    "p_reject_excl1": None,
                    "pool_copy_share_pct": round(copy_frac[(L, t)] * 100.0, 2),
                }
                continue
            p_rej = float(stats.norm.cdf((diff - pred_excl1_pp) / se))
            raw_cell[(L, t)] = (diff, se, pred_excl1_pp)
            row_out[f"T{t}"] = {
                "status": "ok",
                "n_matches": int(len(both_v)),
                "N_same": N1,
                "N_next": N2,
                "same_pct": round(float(res["rate1_pct"]), 3),
                "next_pct": round(float(res["rate2_pct"]), 3),
                "diff_pp": round(diff, 3),
                "se_pp": round(se, 3),
                "ci95_pp": [round(float(x), 3) for x in res["ci95_pp"]],
                "p_two_sided": float(res["p_two_sided"]),
                "K_t_theory": round(kt, 2),
                "pred_excl1_pp": round(pred_excl1_pp, 3),
                "p_reject_excl1": float(p_rej),
                "rejected_005": bool(p_rej < 0.05),
                "rejected_001": bool(p_rej < 0.01),
                "pool_copy_share_pct": round(copy_frac[(L, t)] * 100.0, 2),
            }
        matrix[f"L{L}"] = row_out

    # Inverse-variance pooled by Shop Level L (rows) and by Tier t (columns) using UNROUNDED SEs
    by_level_pooled = {}
    for L in range(1, 7):
        keys_l = [(L, t) for t in range(1, L + 1) if (L, t) in raw_cell]
        if keys_l:
            ws = [1.0 / (raw_cell[k][1] ** 2) for k in keys_l]
            wsum = sum(ws)
            diff_p = sum(w * raw_cell[k][0] for w, k in zip(ws, keys_l)) / wsum
            pred_p = sum(w * raw_cell[k][2] for w, k in zip(ws, keys_l)) / wsum
            se_p = math.sqrt(1.0 / wsum)
            p_rej = float(stats.norm.cdf((diff_p - pred_p) / se_p))
            by_level_pooled[f"L{L}"] = {
                "diff_pp": round(diff_p, 3),
                "se_pp": round(se_p, 3),
                "pred_excl1_pp": round(pred_p, 3),
                "p_reject_excl1": float(p_rej),
                "n_tiers": len(keys_l),
                "note": "exploratory inverse-variance independent approximation across tiers (ignores cross-tier covariance)",
            }

    by_tier_pooled = {}
    for t in range(1, 7):
        keys_t = [(L, t) for L in range(t, 7) if (L, t) in raw_cell]
        if keys_t:
            ws = [1.0 / (raw_cell[k][1] ** 2) for k in keys_t]
            wsum = sum(ws)
            diff_p = sum(w * raw_cell[k][0] for w, k in zip(ws, keys_t)) / wsum
            se_p = math.sqrt(1.0 / wsum)
            pred = raw_cell[keys_t[0]][2]
            p_rej = float(stats.norm.cdf((diff_p - pred) / se_p))
            by_tier_pooled[f"T{t}"] = {
                "diff_pp": round(diff_p, 3),
                "se_pp": round(se_p, 3),
                "ci95_pp": [round(diff_p - 1.96 * se_p, 3), round(diff_p + 1.96 * se_p, 3)],
                "pred_excl1_pp": round(pred, 3),
                "p_reject_excl1": float(p_rej),
                "n_levels": len(keys_t),
                "note": "exploratory inverse-variance independent approximation across levels (ignores cross-level covariance)",
            }

    all_ok_keys = [(L, t) for L in range(1, 7) for t in range(1, L + 1) if (L, t) in raw_cell]
    all_ok = [matrix[f"L{L}"][f"T{t}"] for (L, t) in all_ok_keys]

    # Holm-Bonferroni adjustment across all tested cells for one-sided excl-1 rejection
    if all_ok:
        m_cells = len(all_ok)
        order = sorted(range(m_cells), key=lambda idx: all_ok[idx]["p_reject_excl1"])
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, all_ok[idx]["p_reject_excl1"] * (m_cells - rank))
            running_max = max(running_max, adj)
            all_ok[idx]["p_reject_excl1_holm"] = float(running_max)
            all_ok[idx]["rejected_holm_005"] = bool(running_max < 0.05)
    z_list = [(raw_cell[k][0] - raw_cell[k][2]) / raw_cell[k][1] for k in all_ok_keys]
    w_iv = [1.0 / (raw_cell[k][1] ** 2) for k in all_ok_keys]
    z_stouffer = sum(math.sqrt(w) * z for w, z in zip(w_iv, z_list)) / math.sqrt(sum(w_iv)) if all_ok_keys else 0.0
    p_global_rej_indep = float(stats.norm.cdf(z_stouffer))

    # Joint match-block bootstrap (B=500) across ALL valid cells simultaneously (using UNROUNDED weights & predictions)
    joint_boot = {}
    if all_ok_keys:
        all_vids_set: set[str] = set()
        cell_data = []
        w_norm = [w / sum(w_iv) for w in w_iv]
        for (L, t), wn in zip(all_ok_keys, w_norm):
            y1m, n1m, y2m, n2m = acc[(L, t)]
            both_v = [v for v in n1m if n1m[v] > 0 and n2m.get(v, 0) > 0]
            all_vids_set.update(both_v)
            cell_data.append((L, t, wn, raw_cell[(L, t)][0], raw_cell[(L, t)][2], both_v, y1m, n1m, y2m, n2m))
        vlist = sorted(all_vids_set)
        v2i = {v: i for i, v in enumerate(vlist)}
        G = len(vlist)
        packed = []
        obs_gap = 0.0
        obs_diff_w = 0.0
        obs_pred_w = 0.0
        for L, t, wn, diff_raw, pred_pp, both_v, y1m, n1m, y2m, n2m in cell_data:
            obs_diff_w += wn * diff_raw
            obs_pred_w += wn * pred_pp
            obs_gap += wn * (diff_raw - pred_pp)
            idx_a = np.array([v2i[v] for v in both_v], dtype=np.int32)
            packed.append((
                wn, pred_pp, idx_a,
                np.array([y1m[v] for v in both_v], dtype=np.float64),
                np.array([n1m[v] for v in both_v], dtype=np.float64),
                np.array([y2m[v] for v in both_v], dtype=np.float64),
                np.array([n2m[v] for v in both_v], dtype=np.float64),
            ))
        rng_jb = np.random.default_rng(20261288 + len(all_ok_keys))
        b_gaps = []
        b_diffs = []
        n_boot_all_cells = 0
        for _ in range(500):
            mult = rng_jb.multinomial(G, np.full(G, 1.0 / G))
            g_acc = d_acc = w_acc = 0.0
            cells_present = 0
            for wn, pred_pp, idx_a, y1a, n1a, y2a, n2a in packed:
                m_c = mult[idx_a]
                sn1 = float(np.dot(m_c, n1a))
                sn2 = float(np.dot(m_c, n2a))
                if sn1 > 0 and sn2 > 0:
                    dp = (float(np.dot(m_c, y1a)) / sn1 - float(np.dot(m_c, y2a)) / sn2) * 100.0
                    d_acc += wn * dp
                    g_acc += wn * (dp - pred_pp)
                    w_acc += wn
                    cells_present += 1
            if cells_present == len(packed):
                n_boot_all_cells += 1
            if w_acc > 0.5:
                b_diffs.append(d_acc / w_acc)
                b_gaps.append(g_acc / w_acc)
        b_gaps_arr = np.array(b_gaps)
        b_diffs_arr = np.array(b_diffs)
        se_jb = float(np.std(b_gaps_arr, ddof=1)) if len(b_gaps_arr) >= 2 else float("nan")
        if len(b_gaps_arr) < 20 or not math.isfinite(se_jb) or se_jb <= 1e-12:
            joint_boot = {
                "status": "degenerate_boot",
                "n_matches": G,
                "n_boot": 500,
                "n_boot_valid": int(len(b_gaps_arr)),
                "n_boot_all_cells_present": int(n_boot_all_cells),
                "iv_weighted_obs_diff_pp": round(obs_diff_w, 4),
                "iv_weighted_pred_excl1_pp": round(obs_pred_w, 4),
                "iv_weighted_gap_obs_minus_pred_pp": round(obs_gap, 4),
                "joint_boot_se_pp": None,
                "joint_boot_ci95_diff_pp": None,
                "joint_boot_z_reject_excl1": None,
                "joint_boot_p_reject_excl1": None,
            }
        else:
            z_jb = obs_gap / se_jb
            p_jb = float(stats.norm.cdf(z_jb))
            joint_boot = {
                "status": "ok",
                "n_matches": G,
                "n_boot": 500,
                "n_boot_valid": int(len(b_gaps_arr)),
                "n_boot_all_cells_present": int(n_boot_all_cells),
                "iv_weighted_obs_diff_pp": round(obs_diff_w, 4),
                "iv_weighted_pred_excl1_pp": round(obs_pred_w, 4),
                "iv_weighted_gap_obs_minus_pred_pp": round(obs_gap, 4),
                "joint_boot_se_pp": round(se_jb, 4),
                "joint_boot_ci95_diff_pp": [round(float(np.percentile(b_diffs_arr, 2.5)), 4), round(float(np.percentile(b_diffs_arr, 97.5)), 4)],
                "joint_boot_z_reject_excl1": round(z_jb, 3),
                "joint_boot_p_reject_excl1": p_jb,
            }

    return {
        "label": label,
        "n_matches": int(r["video_id"].nunique()),
        "n_excluded_audited_non_ordinary_rolls": n_excl_audited,
        "slot_rule": "L1-L4: all valid slots (Slots 0..4); L5-L6: Miracle-clean Slots 0..3 (excl. Slot 4)",
        "matrix_6x6": matrix,
        "by_level_iv_pooled": by_level_pooled,
        "by_tier_iv_pooled": by_tier_pooled,
        "joint_match_block_bootstrap": joint_boot,
        "exploratory_stouffer_indep_z": round(float(z_stouffer), 3),
        "exploratory_stouffer_indep_p_reject": p_global_rej_indep,
        "global_excl1_z": joint_boot["joint_boot_z_reject_excl1"] if joint_boot else None,
        "global_excl1_p_reject": joint_boot["joint_boot_p_reject_excl1"] if joint_boot else None,
        "n_cells_tested": len(all_ok),
        "n_cells_rejected_005": sum(1 for c in all_ok if c["rejected_005"]),
        "n_cells_rejected_holm_005": sum(1 for c in all_ok if c.get("rejected_holm_005")),
        "holm_rejected_cells": [f"L{L}T{t}" for (L, t), c in zip(all_ok_keys, all_ok) if c.get("rejected_holm_005")],
        "n_cells_sig_pos_005": sum(1 for c in all_ok if c["p_two_sided"] < 0.05 and c["diff_pp"] > 0),
        "sig_pos_definition": "two-sided Wald p < 0.05 AND diff_pp > 0 (uncorrected; note ci95_pp uses match-block bootstrap percentiles while sig_pos count uses Wald p)",
        "cell_rejection_definition": "one-sided p_reject_excl1 < 0.05 (uncorrected nominal; Holm-adjusted count in n_cells_rejected_holm_005)",
    }


def main():
    t0 = time.time()
    gd_dual = htv.build_dual_era_gamedata(
        REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1",
        REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1",
    )
    kt_mean, copy_frac = compute_official_kt_and_shares(gd_dual)

    rolls = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "card_draws_clean.parquet")
    rewards = pd.read_parquet(REPO_ROOT / "data" / "dataset_mega_v3" / "reward_offers_clean.parquet")
    rolls, draws, rewards, _ = htv.split_multimatch_vods(rolls, draws, rewards)

    res_all = run_6x6("ALL", rolls, gd_dual, kt_mean, copy_frac)
    r_post = rolls[rolls["patch_era"].astype(str) == "v3_1_1_post1202"].reset_index(drop=True)
    res_post = run_6x6("POST_1202", r_post, gd_dual, kt_mean, copy_frac)

    # Attach canonical H4 T6 reward excl-1 test for L6xT6 supplement (note: only constrains models sharing one blacklist across shop & reward!)
    p_audit_path = REPO_ROOT / "results" / "v5_canonical_p_audit.json"
    h4_t6_supp = {}
    if p_audit_path.exists():
        pa = json.loads(p_audit_path.read_text(encoding="utf-8"))
        h4_t6_supp = {
            "all": pa.get("all", {}).get("h4_reward_per_tier_excl1", {}).get("T6", {}),
            "post_1202": pa.get("post_1202", {}).get("h4_reward_per_tier_excl1", {}).get("T6", {}),
        }

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": (
            "within-match paired |dr|=0 vs |dr|=1, cross-slot (s1!=s2), opportunity-weighted ratio-of-sums per cell; "
            "dual-era canonicalized; L1-L4 all slots, L5-L6 Slots 0..3; "
            "theoretical reference pred_excl1_pp uses v3.1.1 random 5+5 Ban average K_t under equal-weight, independent-per-round uniform exclusion (not per-match Ban solved); "
            "joint match-block bootstrap (B=500) across all cells simultaneously"
        ),
        "K_t_theory_active_ops": {f"T{t}": round(v, 2) for t, v in kt_mean.items()},
        "pred_excl1_pp_by_tier": {f"T{t}": round(100.0 / (kt_mean[t] * (kt_mean[t] - 1.0)), 3) for t in range(1, 7)},
        "h4_t6_reward_supplement_note": (
            "Descriptive comparison of deduped H4 triple-merge rewards against an uncalibrated r/(K-1) reference model "
            "(within-round exact-frozenset dedup is not simulated in the reference model; constrains only models sharing a blacklist across shop & rewards)."
        ),
        "h4_t6_reward_supplement": h4_t6_supp,
        "all": res_all,
        "post_1202": res_post,
    }
    out_p = REPO_ROOT / "results" / "excl1_matrix_6x6.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved upgraded {out_p} in {time.time() - t0:.1f}s")

    for ek in ["all", "post_1202"]:
        d = out[ek]
        jb = d.get("joint_match_block_bootstrap") or {}
        if jb.get("status") == "ok" and jb.get("joint_boot_p_reject_excl1") is not None:
            jb_str = f"Joint-Boot Z={jb['joint_boot_z_reject_excl1']} p_rej={jb['joint_boot_p_reject_excl1']:.2e}"
        else:
            jb_str = f"Joint-Boot status={jb.get('status', 'none')} (valid={jb.get('n_boot_valid', 0)}/{jb.get('n_boot', 0)})"
        print(f"\n================ 6x6 Matrix: {d['label']} ({d['n_matches']} matches) | {jb_str} (exploratory indep Stouffer Z={d['exploratory_stouffer_indep_z']}) | sig_pos_005={d['n_cells_sig_pos_005']}/{d['n_cells_tested']} | rej_005={d['n_cells_rejected_005']}/{d['n_cells_tested']} ================")
        hdr = "      " + " | ".join(f"     T{t} (pred +{100/(kt_mean[t]*(kt_mean[t]-1)):.2f})    " for t in range(1, 7))
        print(hdr)
        for L in range(1, 7):
            parts = []
            for t in range(1, 7):
                c = d["matrix_6x6"][f"L{L}"][f"T{t}"]
                if c is None:
                    parts.append("            —            ")
                elif c["status"] != "ok":
                    parts.append(f"  lowN(M={c['n_matches']}, {c['N_same']}/{c['N_next']})  ".center(25))
                else:
                    flag = "**" if c["rejected_001"] else ("* " if c["rejected_005"] else "  ")
                    parts.append(f"{c['diff_pp']:+6.2f}±{c['se_pp']:4.2f} p={c['p_reject_excl1']:.3f}{flag}".ljust(25))
            lvp = d["by_level_iv_pooled"].get(f"L{L}", {})
            lv_s = f" | Row: {lvp.get('diff_pp',0):+.2f}±{lvp.get('se_pp',0):.2f} (p_rej={lvp.get('p_reject_excl1',1):.4f})" if lvp else ""
            print(f"  L{L}: " + " | ".join(parts) + lv_s)
        print("  Pooled by Tier:", {k: f"{v['diff_pp']:+.2f}±{v['se_pp']:.2f}pp (pred +{v['pred_excl1_pp']:.2f}, p_rej={v['p_reject_excl1']:.5f})" for k, v in d["by_tier_iv_pooled"].items()})


if __name__ == "__main__":
    main()
