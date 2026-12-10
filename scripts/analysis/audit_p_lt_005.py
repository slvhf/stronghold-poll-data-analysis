#!/usr/bin/env python3
"""
Comprehensive P-Value & Dual-Era Statistical Audit for the Arknights Stronghold Protocol
(卫戍协议) Shop Study, running directly on top of the repository root (`scripts/analysis/`).

Uses the canonical `378fb93+` pipeline:
  - `htv.build_dual_era_gamedata` + `htv.canonicalize_dual_era_tables` (unified operator names)
  - `htv.split_multimatch_vods` -> 1,074 ALL / 346 Post-12.2 matches
  - `htv.assign_true_round_seq` (Bug #8 stuck-round & impossible (round, lv) repair)
  - H4 confirm-buy overlay ghost filter & Slot-4 Miracle sensitivity

Outputs `results/v5_canonical_p_audit.json` with the exact top-level schema:
  - `"all"` and `"post_1202"`, each containing:
      * `"per_tier_excl1_blacklist_test"` (T1..T6 exact schema + combined meta + H4 T6 excl-1 + whole-pool k bounds)
      * `"same_page_audit"` (verified 1..5-same excluding all 6 frame-audited non-ordinary pages + within-page vs cross-slot ratio)
      * `"slot_uniformity"` (Zero-Miracle L5_T5 & L6_T6, all 5 slots AND slots 0..3 excl. Slot-4 Miracle sensitivity)
      * `"near20_curve"` (primary_unbiased, sensitivity_same_pos_filtered, span_le1200s, single_round_ge20d)
  - `"p_audit_summary"` (concise verified 378fb93 resolution of every former & remaining p < 0.05)
  - `"inventory_p_lt_006"`, `"theoretical_pool_benchmarks"`, `"root_cause_diagnostics"`
"""
from __future__ import annotations

import collections
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
RES_DIR = REPO / "results"
DS_DIR = REPO / "data" / "dataset_mega_v3"
V311_DIR = REPO / "data" / "game_spec" / "act3autochess-v3_1_1"
V31_DIR = REPO / "data" / "game_spec" / "act3autochess-v3_1"
OUT_JSON = RES_DIR / "v5_canonical_p_audit.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv  # noqa: E402
from audited_exclusions import AUDITED_NON_ORDINARY_ROLL_IDS  # noqa: E402


def base_vid(vid: str) -> str:
    return vid.split("#")[0]


def _is_full_precision_key(key: str) -> bool:
    lk = key.lower()
    return (
        lk == "p"
        or lk.startswith("p_")
        or lk.endswith("_p")
        or "_p_" in lk
        or "pvalue" in lk
        or "tost" in lk
        or "theory_expected_n" in lk
        or "theory_pct" in lk
        or "theo_mult_norep" in lk
    )


def round_floats(obj: Any, nd: int = 5, preserve_full: bool = False) -> Any:
    if isinstance(obj, dict):
        return {k: round_floats(v, nd, preserve_full=(preserve_full or _is_full_precision_key(str(k)))) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, nd, preserve_full=preserve_full) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v if preserve_full else round(v, nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# 1. Selected-field nominal p-value inventory across the 5 legacy result files
#    (excludes positive controls, top5 lists, same-slot diagnostics, and TOST)
# ---------------------------------------------------------------------------

def walk_pvals(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in (
                "p_two_sided", "p_value", "p_paired", "p_paired_emp",
                "p_fisher", "p", "p_raw", "p_vs_uniform",
                "t4_p_vs_uniform", "t4_p_vs_exact",
            ) and isinstance(v, (int, float)):
                info = {}
                for fk in (
                    "diff_pp", "diff", "diff_mean", "diff_emp", "se_used_pp", "se",
                    "z", "n_matches", "n_blocks", "n_match_level_blocks",
                    "N1", "N2", "total_weight", "obs_pct", "null_pct",
                    "rate1_pct", "rate2_pct", "obs", "shuf",
                    "obs_mean_chi2_df", "null_mean_chi2_df", "lag", "k", "chi2", "df",
                ):
                    if fk in obj:
                        info[fk] = obj[fk]
                if "ci95_pp" in obj:
                    info["ci95_pp"] = obj["ci95_pp"]
                yield (f"{path}.{k}" if path else k, float(v), info)
            elif k != "tost":
                yield from walk_pvals(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, dict) and "lag" in item:
                lbl = f"lag{item['lag']}"
            elif isinstance(item, dict) and "k" in item:
                lbl = f"k{item['k']}"
            else:
                lbl = str(idx)
            yield from walk_pvals(item, f"{path}[{lbl}]")


def scan_canonical_results() -> dict[str, Any]:
    files = [
        "video_stats_bundle.json",
        "video_stats_bundle_post1202.json",
        "comment_challenge_checks.json",
        "comment_challenge_checks_post1202.json",
        "near20_curve.json",
    ]
    out: dict[str, Any] = {}
    tot_hyp_all = 0
    tot_lt05_all = 0
    tot_hyp_post = 0
    tot_lt05_post = 0
    for fname in files:
        data = json.loads((RES_DIR / fname).read_text(encoding="utf-8"))
        rows = list(walk_pvals(data))
        non_pc = [
            r for r in rows
            if not r[0].startswith("positive_controls.") and "top5_pairs_raw" not in r[0]
        ]
        hyp = [r for r in non_pc if "same_slot_lag1_diagnostic" not in r[0]]
        lt05_hyp = [r for r in hyp if r[1] < 0.05]
        lt06_hyp = [r for r in hyp if r[1] < 0.06]
        if fname in ("video_stats_bundle.json", "comment_challenge_checks.json"):
            tot_hyp_all += len(hyp)
            tot_lt05_all += len(lt05_hyp)
        elif fname in ("video_stats_bundle_post1202.json", "comment_challenge_checks_post1202.json"):
            tot_hyp_post += len(hyp)
            tot_lt05_post += len(lt05_hyp)
        out[fname] = {
            "n_total_p_fields": len(rows),
            "n_non_pc": len(non_pc),
            "n_hypothesis_excl_sameslot_diag": len(hyp),
            "expected_false_positives_at_005": round(0.05 * len(hyp), 2),
            "n_p_lt_005_excl_sameslot_diag": len(lt05_hyp),
            "n_p_lt_006_excl_sameslot_diag": len(lt06_hyp),
            "hits_p_lt_006_excl_sameslot_diag": [
                {"metric_path": pth, "p_value": pv, **info} for pth, pv, info in lt06_hyp
            ],
        }
    out["multiple_testing_summary"] = {
        "all_core_n_tests": tot_hyp_all,
        "all_core_p_lt_005": tot_lt05_all,
        "all_core_expected_at_005": round(0.05 * tot_hyp_all, 2),
        "post1202_core_n_tests": tot_hyp_post,
        "post1202_core_p_lt_005": tot_lt05_post,
        "post1202_core_expected_at_005": round(0.05 * tot_hyp_post, 2),
    }
    return out


# ---------------------------------------------------------------------------
# 2. Canonical 378fb93 Dataset Loader (calls htv.assign_true_round_seq directly!)
# ---------------------------------------------------------------------------

def load_canonical_378fb93_era(era: str, gd: dict[str, Any]) -> dict[str, Any]:
    rolls = pd.read_parquet(DS_DIR / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(DS_DIR / "card_draws_clean.parquet")
    rewards = pd.read_parquet(DS_DIR / "reward_offers_clean.parquet")

    if era == "post1202":
        keep_vids = set(rolls[rolls["patch_era"] == "v3_1_1_post1202"]["video_id"].astype(str))
        rolls = rolls[rolls["patch_era"] == "v3_1_1_post1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_1_post1202"].copy()
        rewards = rewards[rewards["video_id"].astype(str).isin(keep_vids)].copy()
    elif era == "pre1202":
        keep_vids = set(rolls[rolls["patch_era"] == "v3_1_pre1202"]["video_id"].astype(str))
        rolls = rolls[rolls["patch_era"] == "v3_1_pre1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_pre1202"].copy()
        rewards = rewards[rewards["video_id"].astype(str).isin(keep_vids)].copy()

    rolls, draws, rewards = htv.canonicalize_dual_era_tables(rolls, draws, rewards, gd)
    rolls, draws, rewards, n_split = htv.split_multimatch_vods(rolls, draws, rewards)
    rolls, rewards, round_repair_info = htv.assign_true_round_seq(rolls, rewards)
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)
    ban_map = htv.solve_exact_match_bans(draws, gd)

    vis_ops = gd["visible_ops"]
    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rvids = r["video_id"].to_numpy()
    rseq = r["refresh_seq_in_match"].to_numpy()
    rrnd_raw = r["round"].to_numpy()
    rtrnd = r["true_round_seq"].to_numpy()
    rplaus = r["round_ocr_plausible"].to_numpy(dtype=bool)
    rlv = r["shop_level"].to_numpy()
    rtsec = r["t_sec"].to_numpy(dtype=np.float64)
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

    by_vid: dict[str, list[int]] = collections.defaultdict(list)
    for i, v in enumerate(rvids):
        by_vid[str(v)].append(i)

    # 378fb93 clean rewards (excludes confirm-buy overlay ghosts + aligns on true_round_seq)
    valid_id_pfx = ("chess_char_", "v31:chess_char_")
    clean_rw = rewards[
        (rewards["is_clean_3card_reward"] == True)  # noqa: E712
        & (rewards["round"] > 0)
        & (rewards["true_round_seq"] > 0)
        & rewards["c0_op_id"].astype(str).str.startswith(valid_id_pfx)
        & rewards["c1_op_id"].astype(str).str.startswith(valid_id_pfx)
        & rewards["c2_op_id"].astype(str).str.startswith(valid_id_pfx)
    ].copy()
    seen_keys = set()
    km = []
    for _, row in clean_rw.iterrows():
        key = (
            str(row["video_id"]),
            int(row["true_round_seq"]),
            frozenset([str(row["c0_op_id"]), str(row["c1_op_id"]), str(row["c2_op_id"])]),
        )
        if key in seen_keys:
            km.append(False)
        else:
            seen_keys.add(key)
            km.append(True)
    rw_dedup = clean_rw[km].reset_index(drop=True)

    return {
        "era": era,
        "r": r,
        "draws": draws,
        "rewards": rewards,
        "rw_dedup": rw_dedup,
        "ban_map": ban_map,
        "n_split": n_split,
        "round_repair_info": round_repair_info,
        "rvids": rvids,
        "rseq": rseq,
        "rrnd_raw": rrnd_raw,
        "rtrnd": rtrnd,
        "rplaus": rplaus,
        "rlv": rlv,
        "rtsec": rtsec,
        "rcb": rcb,
        "rzm": rzm,
        "rspec": rspec,
        "rmut": rmut,
        "rfrz": rfrz,
        "rcards": rcards,
        "by_vid": by_vid,
    }


def compact_stat(res: dict[str, Any]) -> dict[str, Any]:
    if "error" in res:
        return res
    out = {
        k: res[k]
        for k in (
            "n_matches", "N1", "N2", "total_weight",
            "obs_pct", "null_pct", "rate1_pct", "rate2_pct",
            "diff_pp", "se_used_pp", "ci95_pp", "z", "p_two_sided",
        )
        if k in res
    }
    if "tost" in res and "0.25pp" in res["tost"]:
        out["p_tost_025"] = res["tost"]["0.25pp"]["p_tost"]
        out["p_tost_050"] = res["tost"]["0.50pp"]["p_tost"]
    if "bf01" in res and "tau_0.50pp" in res["bf01"]:
        out["bf01_pos_050"] = res["bf01"]["tau_0.50pp"]["bf01_positive_wave"]
    return out


# ---------------------------------------------------------------------------
# 3. Official Theoretical Pool Benchmarks (v3_1_1, 300 random 5+5 Ban sets)
# ---------------------------------------------------------------------------

def exact_probs_no_rep_5slot(counts: list[int]) -> np.ndarray:
    c = np.array(counts, dtype=np.float64)
    N = int(c.sum())
    denom = math.comb(N, 5)
    c5 = sum(math.comb(int(x), 5) for x in c)
    c4 = sum(math.comb(int(x), 4) * (N - int(x)) for x in c)
    c3 = sum(math.comb(int(x), 3) * math.comb(N - int(x), 2) for x in c)
    e = np.zeros(6, dtype=np.float64)
    e[0] = 1.0
    for x in c:
        e[1:6] += e[0:5] * x
    p1 = e[5] / denom
    p3 = c3 / denom
    p4 = c4 / denom
    p5 = c5 / denom
    p2 = 1.0 - p1 - p3 - p4 - p5
    return np.array([p1, p2, p3, p4, p5])


def compute_theoretical_pool_benchmarks(gd: dict[str, Any]) -> dict[str, Any]:
    cfg = json.load(open(V311_DIR / "config.json", encoding="utf-8"))
    pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
    vis_v311 = gd["visible_ops_v311_only"]
    core_b, addon_b = list(gd["core_bonds"]), list(gd["addon_bonds"])
    vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_v311.items()]

    rng = np.random.default_rng(2026)
    N_BANS = 300
    theo_mult = {lv: np.zeros(5) for lv in [4, 5, 6]}
    theo_norep_fresh = {lv: [] for lv in range(1, 7)}
    theo_norep_depl25 = {lv: [] for lv in range(1, 7)}
    theo_N = {lv: [] for lv in range(1, 7)}
    theo_K_tier = {t: [] for t in range(1, 7)}

    for _ in range(N_BANS):
        oc_off = set(rng.choice(core_b, 5, replace=False))
        oa_off = set(rng.choice(addon_b, 5, replace=False))
        act = [
            (tr, pc_4p[tr])
            for _, tr, oc, oa in vis_list
            if ((not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True))
        ]
        for t in range(1, 7):
            theo_K_tier[t].append(sum(1 for tr, _ in act if tr == t))
        for lv in range(1, 7):
            cs = np.array([cp for tr, cp in act if tr <= lv], dtype=np.float64)
            N = float(cs.sum())
            p = cs / N
            hhi = float(np.sum(p * p))
            theo_N[lv].append(N)
            theo_norep_fresh[lv].append(-(1.0 - hhi) / (N - 1.0) * 100.0)
            theo_norep_depl25[lv].append(-(1.0 - hhi) / (0.75 * N - 1.0) * 100.0)
        for lv in [4, 5, 6]:
            theo_mult[lv] += exact_probs_no_rep_5slot([cp for tr, cp in act if tr <= lv])

    for lv in [4, 5, 6]:
        theo_mult[lv] /= N_BANS

    return {
        "theo_mult_arrays": theo_mult,
        "theo_mult_norep_5slot": {str(lv): theo_mult[lv].tolist() for lv in [4, 5, 6]},
        "norep_same_page_shift_pp": {
            f"L{lv}": {
                "mean_fresh_copies_4p": float(np.mean(theo_N[lv])),
                "fresh_shift_pp": float(np.mean(theo_norep_fresh[lv])),
                "depl25pct_shift_pp": float(np.mean(theo_norep_depl25[lv])),
            }
            for lv in range(1, 7)
        },
        "mean_active_ops_by_tier": {f"T{t}": float(np.mean(theo_K_tier[t])) for t in range(1, 7)},
    }


# ---------------------------------------------------------------------------
# 4. Per-Era Canonical Block for `script_builder_v5.py` ("all" / "post_1202")
# ---------------------------------------------------------------------------

def compute_near20_for_ctx(ctx: dict[str, Any]) -> dict[str, Any]:
    r = ctx["r"]
    rids = r["clean_roll_id"].astype(str).to_numpy()
    rcb = ctx["rcb"]
    rspec = ctx["rspec"]
    rmut = ctx["rmut"]
    rfrz = ctx["rfrz"]
    rcards = ctx["rcards"]
    rtsec = ctx["rtsec"]

    def run_curve(filter_sp: bool, single_round_only: bool, max_span_s: float | None, seed: int) -> dict[str, Any]:
        seqs = []
        n_sp_ge2 = n_trans = n_excl_audited = 0
        gcols = ["video_id", "true_round_seq", "shop_level"] if single_round_only else ["video_id", "shop_level"]
        for gkey, grp in r.groupby(gcols, sort=False):
            lv = int(gkey[-1])
            vid = str(gkey[0])
            if lv < 3 or lv > 6:
                continue
            seq_ops = []
            seq_ts = []
            prev_pos = None
            for idx in grp.index.to_numpy():
                if not rcb[idx] or rspec[idx] or rmut[idx] or rfrz[idx]:
                    continue
                if rids[idx] in AUDITED_NON_ORDINARY_ROLL_IDS:
                    n_excl_audited += 1
                    continue
                pmap = {s: o for s, o, _ in rcards[idx]}
                if len(pmap) < 3:
                    continue
                if prev_pos is not None:
                    n_trans += 1
                    sp = sum(1 for s, v in pmap.items() if prev_pos.get(s) == v)
                    if sp >= 2:
                        n_sp_ge2 += 1
                        if filter_sp:
                            continue
                prev_pos = pmap
                seq_ops.append(list(pmap.values()))
                seq_ts.append(float(rtsec[idx]))
            if len(seq_ops) >= 20:
                if max_span_s is not None and (max(seq_ts) - min(seq_ts)) > max_span_s:
                    continue
                seqs.append((vid, lv, seq_ops))
        if not seqs:
            return {"n_sequences": 0, "n_matches": 0, "points": []}
        rng = np.random.default_rng(seed)
        obs_c = np.zeros((len(seqs), 20))
        sh_c = np.zeros((len(seqs), 20))
        mids = []
        n_perm = 200
        for si, (vid, _, ops_list) in enumerate(seqs):
            mids.append(vid)
            L = len(ops_list)
            ns = L - 19
            oa = np.zeros(20)
            for st in range(ns):
                seen = set()
                for k in range(20):
                    seen.update(ops_list[st + k])
                    oa[k] += len(seen)
            obs_c[si] = oa / ns
            sa = np.zeros(20)
            for _ in range(n_perm):
                perm = rng.permutation(L)
                seen = set()
                for k in range(20):
                    seen.update(ops_list[perm[k]])
                    sa[k] += len(seen)
            sh_c[si] = sa / n_perm
        um = sorted(set(mids))
        m2i = {m: i for i, m in enumerate(um)}
        mi = np.array([m2i[m] for m in mids])
        G = len(um)
        points = []
        for k in range(1, 21):
            dk = obs_c[:, k - 1] - sh_c[:, k - 1]
            md = float(dk.mean())
            cs = np.bincount(mi, weights=dk - md, minlength=G)
            se = math.sqrt(float(np.sum(cs ** 2)) / (len(seqs) ** 2) * (G / max(1, G - 1)))
            p = None if filter_sp else (float(math.erfc(abs(md / se) / math.sqrt(2.0))) if se > 1e-12 else None)
            points.append({
                "k": k,
                "obs": round(float(obs_c[:, k - 1].mean()), 3),
                "shuf": round(float(sh_c[:, k - 1].mean()), 3),
                "diff": round(md, 4),
                "se": round(se, 4),
                "p": p,
            })
        res_c = {
            "filter_same_pos_ge2": filter_sp,
            "n_sequences": len(seqs),
            "n_matches": G,
            "n_excluded_audited_non_ordinary_rolls": n_excl_audited,
            "n_permutations": n_perm,
            "n_transitions_sp_ge2": n_sp_ge2,
            "n_transitions_total": n_trans,
            "pct_sp_ge2": round(n_sp_ge2 / max(1, n_trans) * 100.0, 3),
            "points": points,
        }
        if filter_sp:
            res_c["descriptive_only_note"] = (
                "Order-dependent same_pos<2 filter applied to observed sequence before shuffling without re-filtering "
                "permuted orders; differences are descriptive sensitivity diagnostics only (p omitted)."
            )
        return res_c

    return {
        "primary_unbiased": run_curve(False, False, None, 20261210),
        "sensitivity_same_pos_filtered": run_curve(True, False, None, 20261211),
        "clean_single_match_span_le1200s_sp_lt2": run_curve(True, False, 1200.0, 20261212),
        "single_round_ge20d_unfiltered": run_curve(False, True, None, 20261213),
        "single_round_ge20d_sp_lt2": run_curve(True, True, None, 20261214),
    }


def compute_era_v5_block(
    ctx: dict[str, Any],
    gd: dict[str, Any],
    theo_bench: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    vis_ops = gd["visible_ops"]
    rcb = ctx["rcb"]
    rzm = ctx["rzm"]
    rspec = ctx["rspec"]
    rmut = ctx["rmut"]
    rfrz = ctx["rfrz"]
    rcards = ctx["rcards"]
    rvids = ctx["rvids"]
    rseq = ctx["rseq"]
    rrnd_raw = ctx["rrnd_raw"]
    rtrnd = ctx["rtrnd"]
    rlv = ctx["rlv"]
    rtsec = ctx["rtsec"]
    theo_mult = theo_bench["theo_mult_arrays"]

    # ------------------------------------------------------------------
    # A. Per-Tier T1..T6 "只减去 1 个干员" (using 378fb93 true_round_seq!)
    #    Primary: clean_baseline (`rcb`, 36,491 ALL / 13,202 POST rolls) for high statistical power
    #    across T1..T5, exact `true_round_seq` dr in {0,1} (with dt<=300s guard on dr==1),
    #    and stable pooled baseline rate r_pool for K_tier & pred_excl1!
    #    Also computes strict Zero-Miracle (`rzm` + exact rseq lag 1..3) sensitivity + H4 T6 excl-1
    #    + whole-pool k=1,2,3,5,10 rejection bounds.
    # ------------------------------------------------------------------
    def run_tier_excl1(use_zm_strict: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        rids_arr = ctx["r"]["clean_roll_id"].astype(str).to_numpy()
        tier_out: dict[str, Any] = {}
        iv_num = iv_den = pred_iv_num = 0.0
        for tr_t in range(1, 7):
            y1m = collections.defaultdict(float)
            n1m = collections.defaultdict(float)
            y2m = collections.defaultdict(float)
            n2m = collections.defaultdict(float)
            for v, idxs in ctx["by_vid"].items():
                if use_zm_strict:
                    for pos in range(len(idxs)):
                        i1 = idxs[pos]
                        if not rzm[i1] or rspec[i1] or rmut[i1] or rfrz[i1] or len(rcards[i1]) < 3 or rids_arr[i1] in AUDITED_NON_ORDINARY_ROLL_IDS:
                            continue
                        lv1 = int(rlv[i1])
                        rn1 = int(rtrnd[i1])
                        c1_t = [(s, o) for s, o, tr in rcards[i1] if tr == tr_t]
                        if not c1_t:
                            continue
                        for lag in (1, 2, 3):
                            if pos + lag >= len(idxs):
                                break
                            i2 = idxs[pos + lag]
                            if rseq[i2] - rseq[i1] != lag:
                                continue
                            if not rzm[i2] or rspec[i2] or rmut[i2] or rfrz[i2] or len(rcards[i2]) < 3 or rids_arr[i2] in AUDITED_NON_ORDINARY_ROLL_IDS:
                                continue
                            if int(rlv[i2]) != lv1:
                                continue
                            dr = int(rtrnd[i2]) - rn1
                            if dr not in (0, 1):
                                continue
                            if dr == 1 and (rtsec[i2] - rtsec[i1]) > 300.0:
                                continue
                            h = o_cnt = 0
                            for s1, op1 in c1_t:
                                for s2, op2, tr2 in rcards[i2]:
                                    if s1 != s2 and tr2 == tr_t:
                                        o_cnt += 1
                                        if op1 == op2:
                                            h += 1
                            if o_cnt > 0:
                                if dr == 0:
                                    y1m[v] += h
                                    n1m[v] += o_cnt
                                else:
                                    y2m[v] += h
                                    n2m[v] += o_cnt
                else:
                    clean = [
                        i for i in idxs
                        if rcb[i] and not rspec[i] and not rmut[i] and not rfrz[i] and len(rcards[i]) >= 3
                        and rids_arr[i] not in AUDITED_NON_ORDINARY_ROLL_IDS
                    ]
                    for a_pos in range(len(clean)):
                        i1 = clean[a_pos]
                        lv1 = int(rlv[i1])
                        rn1 = int(rtrnd[i1])
                        c1_t = [(s, o) for s, o, tr in rcards[i1] if tr == tr_t]
                        if not c1_t:
                            continue
                        for step in (1, 2, 3):
                            b_pos = a_pos + step
                            if b_pos >= len(clean):
                                break
                            i2 = clean[b_pos]
                            if int(rlv[i2]) != lv1:
                                continue
                            dr = int(rtrnd[i2]) - rn1
                            if dr not in (0, 1):
                                continue
                            if dr == 1 and (rtsec[i2] - rtsec[i1]) > 300.0:
                                continue
                            h = o_cnt = 0
                            for s1, op1 in c1_t:
                                for s2, op2, tr2 in rcards[i2]:
                                    if s1 != s2 and tr2 == tr_t:
                                        o_cnt += 1
                                        if op1 == op2:
                                            h += 1
                            if o_cnt > 0:
                                if dr == 0:
                                    y1m[v] += h
                                    n1m[v] += o_cnt
                                else:
                                    y2m[v] += h
                                    n2m[v] += o_cnt

            res = htv.cluster_ratio_diff(y1m, n1m, y2m, n2m, n_boot=1000, seed=20261220 + tr_t + (50 if use_zm_strict else 0))
            if "error" in res:
                tier_out[f"T{tr_t}"] = res
                continue
            r1 = float(res["rate1_pct"])
            r2 = float(res["rate2_pct"])
            N1_v, N2_v = int(res["N1"]), int(res["N2"])
            r_pool = (r1 * N1_v + r2 * N2_v) / max(1, N1_v + N2_v)
            k_eff = 100.0 / r_pool if r_pool > 0 else theo_bench["mean_active_ops_by_tier"][f"T{tr_t}"]
            k_theo = theo_bench["mean_active_ops_by_tier"][f"T{tr_t}"]
            pred_excl1 = r_pool / max(1.0, k_eff - 1.0)
            pred_excl2 = r_pool * 2.0 / max(1.0, k_eff - 2.0)
            se = float(res["se_used_pp"])
            diff = float(res["diff_pp"])
            if not math.isfinite(se) or se <= 1e-12:
                tier_out[f"T{tr_t}"] = {
                    "status": "degenerate_se",
                    "n_matches": int(res["n_matches"]),
                    "N_same_rnd": N1_v,
                    "N_next_rnd": N2_v,
                    "diff_pp": round(diff, 3),
                    "se_used_pp": None,
                    "p_reject_excl1_op": None,
                    "rejected_excl1_at_005": False,
                    "underpowered_low_N2": True,
                }
                continue
            p_rej1 = float(stats.norm.cdf((diff - pred_excl1) / se))
            p_rej2 = float(stats.norm.cdf((diff - pred_excl2) / se))
            ci95_hi = float(res["ci95_pp"][1])
            k_u95 = max(0.0, k_eff * ci95_hi / max(1e-9, r_pool + ci95_hi)) if ci95_hi > 0 else 0.0
            power_1 = float(stats.norm.sf(1.6448536 - pred_excl1 / se))

            tier_out[f"T{tr_t}"] = {
                "status": "ok",
                "n_matches": int(res["n_matches"]),
                "N_same_rnd": N1_v,
                "N_next_rnd": N2_v,
                "same_rnd_within_tier_pct": round(r1, 3),
                "next_rnd_within_tier_pct": round(r2, 3),
                "pooled_within_tier_pct": round(r_pool, 3),
                "diff_pp": round(diff, 3),
                "se_used_pp": round(se, 3),
                "ci95_pp": [round(float(x), 3) for x in res["ci95_pp"]],
                "p_two_sided": float(res["p_two_sided"]),
                "implied_active_ops_K": round(k_eff, 1),
                "official_mean_active_ops_K": round(k_theo, 1),
                "predicted_excl1_op_pp": round(pred_excl1, 3),
                "p_reject_excl1_op": p_rej1,
                "rejected_excl1_at_005": bool(p_rej1 < 0.05),
                "predicted_excl2_op_pp": round(pred_excl2, 3),
                "p_reject_excl2_op": p_rej2,
                "upper95_max_excluded_ops_in_tier": round(k_u95, 2),
                "upper95_note": "conditional fixed-baseline model conversion plugging the upper 95% CI endpoint into K_eff*U/(r_pool+U) (clipped at 0 when U<0; not an unconditional 95% confidence bound on hidden counts)",
                "power_to_detect_excl1_alpha05": round(power_1, 3),
                "underpowered_low_N2": bool(N2_v < 250),
            }
            if N2_v >= 250:
                w_iv = 1.0 / (se * se)
                iv_num += w_iv * (diff - pred_excl1)
                iv_den += w_iv
                pred_iv_num += w_iv * pred_excl1

        if iv_den > 0:
            comb_se = math.sqrt(1.0 / iv_den)
            comb_diff_minus_excl1 = iv_num / iv_den
            comb_pred = pred_iv_num / iv_den
            comb_z = comb_diff_minus_excl1 / comb_se
            comb_p = float(stats.norm.cdf(comb_z))
            meta_status = "ok"
        else:
            comb_se = comb_diff_minus_excl1 = comb_pred = comb_z = comb_p = None
            meta_status = "no_valid_tiers"
        meta = {
            "status": meta_status,
            "tiers_included": [tk for tk, tv in tier_out.items() if isinstance(tv, dict) and tv.get("status") == "ok" and not tv.get("underpowered_low_N2")],
            "iv_weighted_pred_excl1_pp": round(comb_pred, 3) if comb_pred is not None else None,
            "iv_weighted_obs_minus_excl1_pp": round(comb_diff_minus_excl1, 3) if comb_diff_minus_excl1 is not None else None,
            "se_pp": round(comb_se, 3) if comb_se is not None else None,
            "z_vs_excl1": round(comb_z, 3) if comb_z is not None else None,
            "p_reject_excl1_every_tier": comb_p,
            "method_note": "exploratory inverse-variance independent approximation across tiers (ignores cross-tier match overlap covariance and estimation uncertainty in r_pool)",
            "n_tiers_individually_rejecting_excl1_at_005": sum(
                1 for tv in tier_out.values() if isinstance(tv, dict) and tv.get("rejected_excl1_at_005")
            ),
        }
        return tier_out, meta

    per_tier_cb, meta_cb = run_tier_excl1(use_zm_strict=False)
    per_tier_zm, meta_zm = run_tier_excl1(use_zm_strict=True)

    # High-power H4 triple-merge reward excl-1 descriptive comparison (uncalibrated for within-round exact-frozenset dedup!)
    h4_s_vs_d = bundle["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]
    h4_excl1: dict[str, Any] = {}
    for tr_s in ("3", "4", "5", "6"):
        st = h4_s_vs_d.get("per_stratum", {}).get(tr_s)
        if not st or "diff_pp" not in st:
            continue
        r1 = float(st["rate1_pct"])
        r2 = float(st["rate2_pct"])
        N1_v, N2_v = int(st["N1"]), int(st["N2"])
        r_pool = (r1 * N1_v + r2 * N2_v) / max(1, N1_v + N2_v)
        k_imp = 300.0 / r_pool if r_pool > 0 else theo_bench["mean_active_ops_by_tier"][f"T{tr_s}"]
        pred1 = r_pool / max(1.0, k_imp - 1.0)
        se = float(st["se_used_pp"])
        diff = float(st["diff_pp"])
        p_rej1 = float(stats.norm.cdf((diff - pred1) / se)) if (math.isfinite(se) and se > 1e-12) else None
        h4_excl1[f"T{tr_s}"] = {
            "inference_status": "descriptive_uncalibrated",
            "n_matches": int(st["n_matches"]),
            "N_same_rnd": N1_v,
            "N_diff_rnd": N2_v,
            "same_rnd_overlap_pct": round(r1, 3),
            "diff_rnd_overlap_pct": round(r2, 3),
            "diff_pp": round(diff, 3),
            "se_used_pp": round(se, 3),
            "ci95_pp": [round(float(x), 3) for x in st["ci95_pp"]],
            "p_two_sided": float(st["p_two_sided"]),
            "implied_active_ops_K": round(k_imp, 1),
            "predicted_excl1_op_pp": round(pred1, 3),
            "p_reject_excl1_op_nominal_uncalibrated": p_rej1,
            "rejected_excl1_at_005": None,
            "calibration_note": "descriptive_uncalibrated: deduped H4 rewards compared against an uncalibrated r/(K-1) reference model (within-round exact-frozenset dedup is not simulated in pred1; formal rejection flag omitted)",
        }

    # Whole-pool H3 same_vs_next_round excluded-k bounds (on 378fb93!)
    h3_sn = bundle["hypotheses"]["h3_per_round_pack"]["same_vs_next_round"]
    h3_diff = float(h3_sn["diff_pp"])
    h3_se = float(h3_sn["se_used_pp"])
    h3_r2 = float(h3_sn["rate2_pct"])
    h3_ci_hi = float(h3_sn["ci95_pp"][1])
    k_eff_whole = 100.0 / h3_r2 if h3_r2 > 0 else 51.0
    by_k = {}
    h3_se_valid = math.isfinite(h3_se) and h3_se > 1e-12
    r_base_75 = 100.0 / 75.0
    for k_ex in (1, 2, 3, 5, 10, 15, 20):
        # Self-consistent equal-weight random-exclusion formula: 100*k / [K*(K-k)] pp (where r_base = 100/K)
        pred_ke = h3_r2 * k_ex / max(1.0, k_eff_whole - k_ex)
        pred_75 = 100.0 * k_ex / (75.0 * max(1.0, 75.0 - k_ex))
        by_k[f"k_{k_ex}"] = {
            "k_excluded_ops": k_ex,
            "pred_pp_copyweighted_keff": round(pred_ke, 4),
            "p_reject_copyweighted_keff": float(stats.norm.cdf((h3_diff - pred_ke) / h3_se)) if h3_se_valid else None,
            "power_alpha05_copyweighted_keff": float(stats.norm.sf(1.6448536 - pred_ke / h3_se)) if h3_se_valid else None,
            "pred_pp_nominal_K75": round(pred_75, 4),
            "p_reject_nominal_K75": float(stats.norm.cdf((h3_diff - pred_75) / h3_se)) if h3_se_valid else None,
            "power_alpha05_nominal_K75": float(stats.norm.sf(1.6448536 - pred_75 / h3_se)) if h3_se_valid else None,
        }
    whole_pool_excl_bounds = {
        "model_note": "Both K_eff=100/r_2 and nominal K=75 use the self-consistent equal-weight random-exclusion formula 100*k/[K*(K-k)] pp (r_base=100/K).",
        "h3_same_vs_next_diff_pp": round(h3_diff, 4),
        "h3_same_vs_next_se_pp": round(h3_se, 4),
        "h3_same_vs_next_ci95_pp": [round(float(x), 4) for x in h3_sn["ci95_pp"]],
        "h3_next_round_rate_pct": round(h3_r2, 4),
        "implied_copyweighted_keff": round(k_eff_whole, 2),
        "upper95_max_excluded_ops_copyweighted_keff": round(
            max(0.0, k_eff_whole * h3_ci_hi / max(1e-9, h3_r2 + h3_ci_hi)) if h3_ci_hi > 0 else 0.0, 2
        ),
        "upper95_max_excluded_ops_nominal_K75": round(
            max(0.0, 75.0 * h3_ci_hi / max(1e-9, r_base_75 + h3_ci_hi)) if h3_ci_hi > 0 else 0.0, 2
        ),
        "by_k": by_k,
    }

    # ------------------------------------------------------------------
    # B. Verified 5-slot same-page multiplicity + within-page vs same-round cross-slot
    #    (using 378fb93 true_round_seq for same-round grouping!)
    # ------------------------------------------------------------------
    hist_raw = collections.Counter()
    hist_ver = collections.Counter()
    lv_cnt_ver = collections.Counter()
    by_vrl = collections.defaultdict(list)
    excluded_list = []
    verified_ge4_list = []
    for i in range(len(ctx["r"])):
        if not rcb[i] or rspec[i] or rmut[i] or rfrz[i] or len(rcards[i]) != 5:
            continue
        ops = [o for _, o, _ in rcards[i]]
        cnts = collections.Counter(ops)
        mx = max(cnts.values())
        hist_raw[mx] += 1
        vid = str(rvids[i])
        rn_raw = int(rrnd_raw[i])
        trn = int(rtrnd[i])
        lv = int(rlv[i])
        top_id, top_n = cnts.most_common(1)[0]
        top_name = vis_ops[top_id]["name"]
        rid_i = str(ctx["r"]["clean_roll_id"].iat[i])
        if rid_i in AUDITED_NON_ORDINARY_ROLL_IDS:
            excluded_list.append({
                "clean_roll_id": rid_i,
                "video_id": vid, "raw_round": rn_raw, "true_round_seq": trn, "shop_level": lv,
                "op_name": top_name, "count": int(top_n),
                "audit_reason": AUDITED_NON_ORDINARY_ROLL_IDS[rid_i],
            })
            continue
        hist_ver[mx] += 1
        lv_cnt_ver[lv] += 1
        by_vrl[(vid, trn, lv)].append(ops)
        if mx >= 4:
            top_id, top_n = cnts.most_common(1)[0]
            verified_ge4_list.append({
                "video_id": vid, "raw_round": rn_raw, "true_round_seq": trn, "shop_level": lv,
                "op_name": vis_ops[top_id]["name"], "count": int(top_n),
            })

    n_ver = sum(hist_ver.values())
    theo_exp = sum(theo_mult[lv] * lv_cnt_ver[lv] for lv in [4, 5, 6])

    w_hits = w_opps = cs_exp = 0.0
    m_wh = collections.defaultdict(float)
    m_wo = collections.defaultdict(float)
    m_ch = collections.defaultdict(float)
    m_co = collections.defaultdict(float)
    n_pg_paired = 0
    for (v, trn, lv), pgs in by_vrl.items():
        if lv not in (4, 5, 6) or len(pgs) < 2:
            continue
        m = len(pgs)
        n_pg_paired += m
        wh = 0
        for ops in pgs:
            for cnt in collections.Counter(ops).values():
                wh += cnt * (cnt - 1) // 2
        slot_cnts = [collections.Counter(ops[s] for ops in pgs) for s in range(5)]
        tot_ds = 0
        for s1 in range(5):
            for s2 in range(s1 + 1, 5):
                c1, c2 = slot_cnts[s1], slot_cnts[s2]
                for oid, n1 in c1.items():
                    if oid in c2:
                        tot_ds += n1 * c2[oid]
        p_cs = (tot_ds - wh) / (10 * m * (m - 1))
        w_hits += wh
        w_opps += 10 * m
        cs_exp += p_cs * (10 * m)
        m_wh[v] += wh
        m_wo[v] += 10 * m
        m_ch[v] += p_cs * (10 * m)
        m_co[v] += 10 * m

    wvc = htv.cluster_ratio_diff(m_wh, m_wo, m_ch, m_co, n_boot=1000, seed=20261211) if (w_opps > 0 and m_wh) else {}
    wvc_ok = isinstance(wvc, dict) and ("diff_pp" in wvc) and (w_opps > 0)
    within_vs_cs_obj = (
        {
            "status": "ok",
            "n_pages": int(n_pg_paired),
            "within_page_pair_pct": round(w_hits / w_opps * 100.0, 4),
            "samernd_crossslot_pair_pct": round(cs_exp / w_opps * 100.0, 4),
            "ratio": round(w_hits / cs_exp, 4) if cs_exp > 0 else None,
            "diff_pp": round(float(wvc["diff_pp"]), 4),
            "ci95_pp": [round(float(x), 4) for x in wvc["ci95_pp"]],
            "p_two_sided": float(wvc["p_two_sided"]),
            "ci_vs_p_note": "ci95_pp is percentile match-block bootstrap 95% CI; p_two_sided is Wald two-sided p using max(SE_cluster, SE_boot)",
        }
        if wvc_ok
        else {
            "status": "no_paired_rounds",
            "n_pages": int(n_pg_paired),
            "within_page_pair_pct": None,
            "samernd_crossslot_pair_pct": None,
            "ratio": None,
            "diff_pp": None,
            "ci95_pp": None,
            "p_two_sided": None,
        }
    )
    same_page_audit = {
        "n_pages_raw": int(sum(hist_raw.values())),
        "n_excluded_audited_special_or_cv": len(excluded_list),
        "excluded_audited_pages": excluded_list,
        "n_pages_verified": int(n_ver),
        "verified_ge4_ordinary_pages": verified_ge4_list,
        "level_counts_verified": {f"L{lv}": int(lv_cnt_ver[lv]) for lv in sorted(lv_cnt_ver.keys())},
        "hist_raw": {str(k): int(hist_raw[k]) for k in range(1, 6)},
        "hist_verified": {str(k): int(hist_ver[k]) for k in range(1, 6)},
        "pct_verified": {str(k): round(hist_ver[k] / max(1, n_ver) * 100.0, 4) for k in range(1, 6)},
        "untouched_4p_norep_theory_expected_n": {str(k): float(theo_exp[k - 1]) for k in range(1, 6)},
        "untouched_4p_norep_theory_pct": {str(k): float(theo_exp[k - 1] / max(1, n_ver) * 100.0) for k in range(1, 6)},
        "within_page_vs_samernd_crossslot": within_vs_cs_obj,
    }

    # ------------------------------------------------------------------
    # C. 5-slot marginal uniformity (Zero-Miracle L5_T5 & L6_T6) + Slot-4 page-paired match-clustered check
    # ------------------------------------------------------------------
    slot_unif: dict[str, Any] = {}
    for target_lv, target_tier in [(5, 5), (6, 6)]:
        hits_s = np.zeros(5, dtype=np.int64)
        tot_s = np.zeros(5, dtype=np.int64)
        page_diffs_by_match: dict[str, list[float]] = collections.defaultdict(list)
        all_page_diffs: list[float] = []
        rids_arr = ctx["r"]["clean_roll_id"].astype(str).to_numpy()
        for i in range(len(ctx["r"])):
            if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or int(rlv[i]) != target_lv:
                continue
            if rids_arr[i] in AUDITED_NON_ORDINARY_ROLL_IDS:
                continue
            if len(rcards[i]) != 5:
                continue
            h_page = [0, 0, 0, 0, 0]
            for s, _, tr in rcards[i]:
                tot_s[s] += 1
                if tr == target_tier:
                    hits_s[s] += 1
                    h_page[s] = 1
            d_pg = (h_page[4] - sum(h_page[:4]) / 4.0) * 100.0
            page_diffs_by_match[str(rvids[i])].append(d_pg)
            all_page_diffs.append(d_pg)
        tbl5 = np.vstack([hits_s, tot_s - hits_s])
        ok5 = tot_s.min() > 0 and tbl5.sum(axis=1).min() > 0
        chi2_5, p_5 = (stats.chi2_contingency(tbl5)[:2]) if ok5 else (None, None)
        tbl4 = np.vstack([hits_s[:4], tot_s[:4] - hits_s[:4]])
        ok4 = tot_s[:4].min() > 0 and tbl4.sum(axis=1).min() > 0
        chi2_4, p_4 = (stats.chi2_contingency(tbl4)[:2]) if ok4 else (None, None)
        # Nominal unpaired two-sided Fisher exact test (ignores within-page pairing & within-match clustering)
        s4_h, s4_n = int(hits_s[4]), int(tot_s[4])
        s03_h, s03_n = int(hits_s[:4].sum()), int(tot_s[:4].sum())
        has_exp = (s4_n > 0 and s03_n > 0)
        p_s4_vs_03 = float(stats.fisher_exact([[s4_h, s4_n - s4_h], [s03_h, s03_n - s03_h]])[1]) if has_exp else None
        # Page-paired, match-clustered cluster-robust SE & two-sided t-test on (slot4 - mean(slots0..3))
        n_pg = len(all_page_diffs)
        G_m = len(page_diffs_by_match)
        mean_diff_pp = float(np.mean(all_page_diffs)) if n_pg > 0 else None
        if G_m >= 2 and n_pg > 0 and mean_diff_pp is not None:
            c_res = np.array([sum(x - mean_diff_pp for x in vals) for vals in page_diffs_by_match.values()], dtype=np.float64)
            se_mc = math.sqrt(float(np.sum(c_res ** 2)) / (n_pg ** 2) * (G_m / (G_m - 1)))
            p_mc = float(2.0 * stats.t.sf(abs(mean_diff_pp / se_mc), df=G_m - 1)) if se_mc > 1e-12 else None
        else:
            se_mc = None
            p_mc = None
        rates = [round(float(hits_s[s] / tot_s[s] * 100.0), 2) if tot_s[s] > 0 else None for s in range(5)]
        valid_rates = [x for x in rates if x is not None]
        slot_unif[f"L{target_lv}_T{target_tier}"] = {
            "status": "ok" if has_exp else "no_exposure",
            "n_rolls_5slot": int(tot_s[0]),
            "n_matches": G_m,
            "total_slots": int(tot_s.sum()),
            "hits_per_slot": [int(x) for x in hits_s],
            "rates_pct": rates,
            "max_min_spread_pp": round(max(valid_rates) - min(valid_rates), 2) if len(valid_rates) >= 2 else None,
            "chi2": round(float(chi2_5), 3) if chi2_5 is not None else None,
            "df": 4,
            "p_value": float(p_5) if p_5 is not None else None,
            "chi2_note": "unpaired cell-level contingency chi-square (ignores within-page pairing and within-match clustering)",
            "slots_0_to_3_excl_miracle_slot": {
                "rates_pct": rates[:4],
                "chi2": round(float(chi2_4), 3) if chi2_4 is not None else None,
                "df": 3,
                "p_value": float(p_4) if p_4 is not None else None,
            },
            "slot4_vs_slots0_3_miracle_leak_check": {
                "status": "ok" if has_exp else "no_exposure",
                "clustered_inference_status": "ok" if p_mc is not None else "insufficient_clusters_or_zero_se",
                "slot4_pct": round(s4_h / s4_n * 100.0, 2) if s4_n > 0 else None,
                "slots0_3_mean_pct": round(s03_h / s03_n * 100.0, 2) if s03_n > 0 else None,
                "diff_pp": round(mean_diff_pp, 2) if mean_diff_pp is not None else None,
                "n_matches": G_m,
                "se_page_paired_match_clustered_pp": round(se_mc, 3) if se_mc is not None else None,
                "p_page_paired_match_clustered": p_mc,
                "p_fisher": p_s4_vs_03,
                "p_fisher_note": "nominal two-sided unpaired unclustered Fisher exact p; see p_page_paired_match_clustered for page-paired match-clustered inference",
            },
        }

    # ------------------------------------------------------------------
    # D. Near-20 curve on 378fb93 (ALL & POST_1202)
    # ------------------------------------------------------------------
    near20 = compute_near20_for_ctx(ctx)

    return {
        "era": ctx["era"],
        "n_matches": int(ctx["r"]["video_id"].nunique()),
        "n_rolls": int(len(ctx["r"])),
        "n_strict_dedup_rewards": int(len(ctx["rw_dedup"])),
        "round_repair_info": ctx["round_repair_info"],
        "per_tier_excl1_blacklist_test": per_tier_cb,
        "per_tier_excl1_combined_meta": meta_cb,
        "per_tier_excl1_zm_strict_sensitivity": {
            "per_tier": per_tier_zm,
            "combined_meta": meta_zm,
        },
        "h4_reward_per_tier_excl1": h4_excl1,
        "whole_pool_excl_k_bounds": whole_pool_excl_bounds,
        "same_page_audit": same_page_audit,
        "slot_uniformity": slot_unif,
        "near20_curve": near20,
    }


# ---------------------------------------------------------------------------
# 5. Residual Forensics on 378fb93 (Multi-round dispersion, H2 no-rep, H1/H3)
# ---------------------------------------------------------------------------

def run_378fb93_residual_diagnostics(ctx: dict[str, Any], gd: dict[str, Any], theo_bench: dict[str, Any], run_mc: bool) -> dict[str, Any]:
    rzm = ctx["rzm"]
    rfrz = ctx["rfrz"]
    rmut = ctx["rmut"]
    rspec = ctx["rspec"]
    rcards = ctx["rcards"]
    rlv = ctx["rlv"]
    rtrnd = ctx["rtrnd"]
    rtsec = ctx["rtsec"]

    # 1. H3 multi-round dispersion under 378fb93 `true_round_seq`:
    #    Compare: (a) 378fb93 default (`true_round_seq`), (b) exclude unsplit >2400s multi-match spans,
    #    (c) drop unflagged within-round same_pos frozen slots, (d) adjacent |d_tr|==1 vs far |d_tr|>=3!
    rng_p = np.random.default_rng(20261261)

    def eval_disp(drop_same_pos: bool, max_tot_span: float | None):
        obs_l, nul_l, blk_vids = [], [], []
        adj_o, adj_n, adj_vids = [], [], []
        far_o, far_n, far_vids = [], [], []
        for vid, idxs in ctx["by_vid"].items():
            by_lr = collections.defaultdict(lambda: collections.defaultdict(list))
            by_lr_ts = collections.defaultdict(lambda: collections.defaultdict(list))
            prev_m = None
            prev_rk = None
            prev_lv = None
            for i in idxs:
                if not (rzm[i] and not rfrz[i] and not rmut[i] and not rspec[i] and len(rcards[i]) >= 4):
                    prev_m = None
                    continue
                lv = int(rlv[i])
                rk_i = int(rtrnd[i])
                cm = {s: o for s, o, _ in rcards[i]}
                by_lr_ts[lv][rk_i].append(float(rtsec[i]))
                for s, oid, _ in rcards[i]:
                    if drop_same_pos and prev_m is not None and prev_rk == rk_i and prev_lv == lv and prev_m.get(s) == oid:
                        continue
                    by_lr[lv][rk_i].append(oid)
                prev_m = cm
                prev_rk = rk_i
                prev_lv = lv

            for lv, rmap in by_lr.items():
                big = {rn: ops for rn, ops in rmap.items() if len(ops) >= 20}
                if len(big) < 3:
                    continue
                rkeys = sorted(big.keys())
                tot_dt = max(max(by_lr_ts[lv][rn]) for rn in rkeys) - min(min(by_lr_ts[lv][rn]) for rn in rkeys)
                if max_tot_span is not None and tot_dt > max_tot_span:
                    continue
                all_o = [o for rn in rkeys for o in big[rn]]
                kept = [o for o, c in collections.Counter(all_o).items() if c >= 3]
                if len(kept) < 8:
                    continue
                o2c = {o: c for c, o in enumerate(kept)}
                R, C = len(rkeys), len(kept)
                mat = np.zeros((R, C))
                tr_l, tc_l = [], []
                for ri, rki in enumerate(rkeys):
                    for o in big[rki]:
                        if o in o2c:
                            ci = o2c[o]
                            mat[ri, ci] += 1
                            tr_l.append(ri)
                            tc_l.append(ci)
                rs = mat.sum(axis=1, keepdims=True)
                cs = mat.sum(axis=0, keepdims=True)
                N = mat.sum()
                if N < 80 or np.any(rs <= 0) or np.any(cs <= 0):
                    continue
                exp_m = rs * cs / N
                df = (R - 1) * (C - 1)
                ov = float(np.sum((mat - exp_m) ** 2 / exp_m) / df)
                tra, tca = np.array(tr_l), np.array(tc_l)
                nv = []
                for _ in range(100):
                    pr = rng_p.permutation(tra)
                    pm = np.zeros((R, C))
                    np.add.at(pm, (pr, tca), 1.0)
                    nv.append(float(np.sum((pm - exp_m) ** 2 / exp_m) / df))
                obs_l.append(ov)
                nul_l.append(float(np.mean(nv)))
                blk_vids.append(str(vid))

                if not drop_same_pos and max_tot_span == 2400.0:
                    for a in range(len(rkeys)):
                        for b in range(a + 1, len(rkeys)):
                            dr = rkeys[b] - rkeys[a]
                            if dr != 1 and dr < 3:
                                continue
                            oa_l, ob_l = big[rkeys[a]], big[rkeys[b]]
                            tot2 = collections.Counter(oa_l) + collections.Counter(ob_l)
                            kp2 = [o for o, c in tot2.items() if c >= 3]
                            if len(kp2) < 8:
                                continue
                            o2c2 = {o: c for c, o in enumerate(kp2)}
                            C2 = len(kp2)
                            m2 = np.zeros((2, C2))
                            t2r, t2c = [], []
                            for ri2, lst2 in enumerate([oa_l, ob_l]):
                                for o in lst2:
                                    if o in o2c2:
                                        ci2 = o2c2[o]
                                        m2[ri2, ci2] += 1
                                        t2r.append(ri2)
                                        t2c.append(ci2)
                            rs2 = m2.sum(axis=1, keepdims=True)
                            cs2 = m2.sum(axis=0, keepdims=True)
                            N2 = m2.sum()
                            if N2 < 40 or np.any(rs2 <= 0) or np.any(cs2 <= 0):
                                continue
                            em2 = rs2 * cs2 / N2
                            df2 = C2 - 1
                            ov2 = float(np.sum((m2 - em2) ** 2 / em2) / df2)
                            t2ra, t2ca = np.array(t2r), np.array(t2c)
                            nv2 = []
                            for _ in range(50):
                                pr2 = rng_p.permutation(t2ra)
                                pm2 = np.zeros((2, C2))
                                np.add.at(pm2, (pr2, t2ca), 1.0)
                                nv2.append(float(np.sum((pm2 - em2) ** 2 / em2) / df2))
                            if dr == 1:
                                adj_o.append(ov2)
                                adj_n.append(float(np.mean(nv2)))
                                adj_vids.append(str(vid))
                            else:
                                far_o.append(ov2)
                                far_n.append(float(np.mean(nv2)))
                                far_vids.append(str(vid))

        def _match_cluster_t(o_arr, n_arr, v_arr):
            d = np.array(o_arr, dtype=np.float64) - np.array(n_arr, dtype=np.float64)
            by_v = collections.defaultdict(list)
            for vi, di in zip(v_arr, d):
                by_v[vi].append(float(di))
            G = len(by_v)
            md = float(d.mean())
            if G >= 2:
                c_res = np.array([sum(x - md for x in vals) for vals in by_v.values()], dtype=np.float64)
                se_mc = math.sqrt(float(np.sum(c_res ** 2)) / (len(d) ** 2) * (G / (G - 1)))
                p_mc = float(2.0 * stats.t.sf(abs(md / se_mc), df=G - 1)) if se_mc > 1e-12 else None
            else:
                se_mc = None
                p_mc = None
            return G, se_mc, p_mc

        if len(obs_l) < 3:
            return {"n_blocks": len(obs_l)}
        oa, na = np.array(obs_l), np.array(nul_l)
        G_blk, se_blk, p_blk_mc = _match_cluster_t(obs_l, nul_l, blk_vids)
        out = {
            "n_blocks": len(obs_l),
            "n_matches": G_blk,
            "obs_mean": float(oa.mean()),
            "null_mean": float(na.mean()),
            "diff_mean": float((oa - na).mean()),
            "p_paired": None if drop_same_pos else float(stats.ttest_rel(oa, na)[1]),
            "p_match_clustered": None if drop_same_pos else p_blk_mc,
        }
        if drop_same_pos:
            out["descriptive_only_note"] = (
                "Order-dependent within-round same-slot duplicate removal applied prior to slot-level permutation "
                "without re-applying slot removal during permutation; diff_mean is a descriptive sensitivity diagnostic only (p omitted)."
            )
        if len(adj_o) >= 3:
            G_a, se_a, p_a_mc = _match_cluster_t(adj_o, adj_n, adj_vids)
            out["adjacent_dr1_pairs"] = {
                "n_pairs": len(adj_o),
                "n_matches": G_a,
                "obs_mean": float(np.mean(adj_o)),
                "null_mean": float(np.mean(adj_n)),
                "diff_mean": float(np.mean(adj_o) - np.mean(adj_n)),
                "p_paired": float(stats.ttest_rel(adj_o, adj_n)[1]),
                "p_match_clustered": p_a_mc,
                "note": "p_paired is nominal unclustered round-pair t-test; p_match_clustered clusters by match",
            }
        if len(far_o) >= 3:
            G_f, se_f, p_f_mc = _match_cluster_t(far_o, far_n, far_vids)
            out["far_dr_ge3_pairs"] = {
                "n_pairs": len(far_o),
                "n_matches": G_f,
                "obs_mean": float(np.mean(far_o)),
                "null_mean": float(np.mean(far_n)),
                "diff_mean": float(np.mean(far_o) - np.mean(far_n)),
                "p_paired": float(stats.ttest_rel(far_o, far_n)[1]),
                "p_match_clustered": p_f_mc,
                "note": "p_paired is nominal unclustered round-pair t-test; p_match_clustered clusters by match",
            }
        return out

    disp_378 = {
        "default_378fb93_true_round": eval_disp(False, None),
        "clean_single_match_span_le2400s": eval_disp(False, 2400.0),
        "drop_unflagged_frozen_same_pos": eval_disp(True, None),
        "clean_span_le2400s_and_drop_frozen": eval_disp(True, 2400.0),
    }

    if run_mc:
        cfg = json.load(open(V311_DIR / "config.json", encoding="utf-8"))
        pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}
        vis_v311 = gd["visible_ops_v311_only"]
        core_b, addon_b = list(gd["core_bonds"]), list(gd["addon_bonds"])
        vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_v311.items()]

        def sim_mc(n_sim: int, n_targets: int, copies_shift: int, frz_p: float, seed: int) -> dict[str, Any]:
            rng = np.random.default_rng(seed)
            ol, nl = [], []
            for _ in range(n_sim):
                oc_off = set(rng.choice(core_b, 5, replace=False))
                oa_off = set(rng.choice(addon_b, 5, replace=False))
                act = [
                    (cid, tr, pc_4p[tr])
                    for cid, tr, oc, oa in vis_list
                    if tr <= 5 and ((not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True))
                ]
                K = len(act)
                pool = np.array([cp for _, _, cp in act], dtype=np.int32)
                buy_ops = rng.choice(K, size=min(n_targets, K), replace=False) if n_targets > 0 else []
                rem = [i for i in range(K) if i not in set(buy_ops)]
                sell_ops = rng.choice(rem, size=min(8, len(rem)), replace=False) if n_targets > 0 else []
                for idx in sell_ops:
                    pool[idx] = max(2, int(pool[idx] * 0.35))
                rnd_draws = []
                for _rn in range(4):
                    r_ops = []
                    prev_pg = None
                    for _rl in range(8):
                        p_cur = pool.copy()
                        pg = [-1] * 5
                        locked = [False] * 5
                        if prev_pg is not None and frz_p > 0:
                            for s in range(5):
                                if rng.random() < frz_p and p_cur[prev_pg[s]] > 0:
                                    ci = prev_pg[s]
                                    pg[s] = ci
                                    locked[s] = True
                                    p_cur[ci] -= 1
                        for s in range(5):
                            if not locked[s]:
                                ci = int(rng.choice(K, p=p_cur / p_cur.sum()))
                                p_cur[ci] = max(0, p_cur[ci] - 1)
                                pg[s] = ci
                            r_ops.append(pg[s])
                        prev_pg = pg
                    rnd_draws.append(r_ops)
                    for idx in buy_ops:
                        pool[idx] = max(0, pool[idx] - copies_shift // 3)
                    for idx in sell_ops:
                        pool[idx] = min(act[idx][2], pool[idx] + copies_shift // 3)
                all_o = [o for lst in rnd_draws for o in lst]
                kept = [o for o, c in collections.Counter(all_o).items() if c >= 3]
                if len(kept) < 8:
                    continue
                o2c = {o: i for i, o in enumerate(kept)}
                C = len(kept)
                mat = np.zeros((4, C))
                tr_l, tc_l = [], []
                for ri, lst in enumerate(rnd_draws):
                    for o in lst:
                        if o in o2c:
                            ci = o2c[o]
                            mat[ri, ci] += 1
                            tr_l.append(ri)
                            tc_l.append(ci)
                rs = mat.sum(axis=1, keepdims=True)
                cs = mat.sum(axis=0, keepdims=True)
                N = mat.sum()
                if N < 80 or np.any(rs <= 0) or np.any(cs <= 0):
                    continue
                exp_m = rs * cs / N
                df = 3 * (C - 1)
                ov = float(np.sum((mat - exp_m) ** 2 / exp_m) / df)
                tra, tca = np.array(tr_l), np.array(tc_l)
                nv = [
                    float(
                        np.sum(
                            (np.bincount(rng.permutation(tra) * C + tca, minlength=4 * C).reshape(4, C) - exp_m) ** 2
                            / exp_m
                        )
                        / df
                    )
                    for _ in range(30)
                ]
                ol.append(ov)
                nl.append(float(np.mean(nv)))
            return {
                "n_sim": len(ol),
                "obs_chi2_df": float(np.mean(ol)),
                "null_chi2_df": float(np.mean(nl)),
                "excess": float(np.mean(ol) - np.mean(nl)),
            }

        disp_378["pure_random_4p_mc_no_personal_pack"] = {
            "static_pool": sim_mc(250, 0, 0, 0.0, 701),
            "targeted_4p_buyout_pivot": sim_mc(250, 12, 12, 0.0, 702),
            "static_plus_2_5pct_unflagged_frozen": sim_mc(250, 0, 0, 0.025, 703),
            "targeted_4p_buyout_plus_2_5pct_frozen": sim_mc(250, 12, 12, 0.025, 704),
        }

    # 2. H2 same_page_dup per-level vs exact analytical without-replacement shift
    h2_per_lv = {}
    weights_lv = {}
    for lv_target in [None, 1, 2, 3, 4, 5, 6]:
        ms = {}
        for vid, idxs in ctx["by_vid"].items():
            by_lv = collections.defaultdict(list)
            for i in idxs:
                if rzm[i] and not rfrz[i] and not rmut[i] and not rspec[i] and len(rcards[i]) >= 3:
                    lv = int(rlv[i])
                    if lv_target is not None and lv != lv_target:
                        continue
                    by_lv[lv].append(i)
            mo = mn = mw = 0.0
            for lv, b_idxs in by_lv.items():
                if len(b_idxs) < 4:
                    continue
                tok = collections.Counter()
                M = 0
                for i in b_idxs:
                    for _, oid, _ in rcards[i]:
                        tok[oid] += 1
                        M += 1
                if M < 10:
                    continue
                nr = sum(c * (c - 1) for c in tok.values()) / (M * (M - 1))
                for i in b_idxs:
                    cards = rcards[i]
                    kc = len(cards)
                    np_i = kc * (kc - 1) // 2
                    dp = sum(1 for a in range(kc) for b in range(a + 1, kc) if cards[a][1] == cards[b][1])
                    mo += dp
                    mn += np_i * nr
                    mw += np_i
            if mw > 0:
                ms[vid] = [mo, mn, mw]
        res = compact_stat(htv.cluster_mean_diff(ms, n_boot=500, seed=200 + (lv_target or 0)))
        key = "ALL" if lv_target is None else f"L{lv_target}"
        if lv_target is not None:
            th = theo_bench["norep_same_page_shift_pp"][key]
            res["theory_fresh_norep_shift_pp"] = th["fresh_shift_pp"]
            res["theory_depl25_norep_shift_pp"] = th["depl25pct_shift_pp"]
            weights_lv[key] = res.get("total_weight", 0)
        h2_per_lv[key] = res
    tot_w = sum(weights_lv.values())
    if tot_w > 0:
        h2_per_lv["ALL"]["level_weighted_theory_fresh_norep_shift_pp"] = (
            sum(weights_lv[f"L{lv}"] * theo_bench["norep_same_page_shift_pp"][f"L{lv}"]["fresh_shift_pp"] for lv in range(1, 7)) / tot_w
        )
        h2_per_lv["ALL"]["level_weighted_theory_depl25_norep_shift_pp"] = (
            sum(weights_lv[f"L{lv}"] * theo_bench["norep_same_page_shift_pp"][f"L{lv}"]["depl25pct_shift_pp"] for lv in range(1, 7)) / tot_w
        )

    # 3. H1 within_round Lag-1 & Lag-3 on 378fb93 true_round_seq with & without sp>=3 lock/ghost filter
    def eval_lag_378(lag_k: int, max_sp: int, seed: int) -> dict[str, Any]:
        ms = {}
        rseq = ctx["rseq"]
        for vid, idxs in ctx["by_vid"].items():
            blocks = collections.defaultdict(list)
            for i in idxs:
                if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or len(rcards[i]) < 3:
                    continue
                blocks[(int(rtrnd[i]), int(rlv[i]))].append(i)
            mo = mn = mw = 0.0
            for _, b_idxs in blocks.items():
                if max_sp < 99:
                    clean_b = []
                    prev_m = None
                    for idx in b_idxs:
                        cm = {s: o for s, o, _ in rcards[idx]}
                        if prev_m is not None and sum(1 for s, o in cm.items() if prev_m.get(s) == o) >= max_sp:
                            continue
                        prev_m = cm
                        clean_b.append(idx)
                    b_idxs = clean_b
                nb = len(b_idxs)
                if nb < max(3, lag_k + 1):
                    continue
                rsm = [{s: o for s, o, _ in rcards[idx]} for idx in b_idxs]
                tot_op = collections.Counter()
                slot_op = [collections.Counter() for _ in range(5)]
                tot_c = 0
                slot_c = [0] * 5
                roc = []
                for sm in rsm:
                    oc = collections.Counter(sm.values())
                    roc.append(oc)
                    for s, o in sm.items():
                        tot_op[o] += 1
                        slot_op[s][o] += 1
                        slot_c[s] += 1
                    tot_c += len(sm)
                ah = ao = 0.0
                for a in range(nb):
                    oc_a = roc[a]
                    sm_a = rsm[a]
                    la = len(sm_a)
                    ah += sum(c * (tot_op[o] - c) for o, c in oc_a.items()) - sum(slot_op[s][o] - 1 for s, o in sm_a.items())
                    ao += la * (tot_c - la) - sum(slot_c[s] - 1 for s in sm_a.keys())
                if ao <= 0:
                    continue
                nr = ah / ao
                for a in range(nb - lag_k):
                    if rseq[b_idxs[a + lag_k]] - rseq[b_idxs[a]] != lag_k:
                        continue
                    h = o = 0
                    for s1, o1 in rsm[a].items():
                        for s2, o2 in rsm[a + lag_k].items():
                            if s1 != s2:
                                o += 1
                                if o1 == o2:
                                    h += 1
                    if o > 0:
                        mo += h
                        mn += o * nr
                        mw += o
            if mw > 0:
                ms[vid] = [mo, mn, mw]
        st = compact_stat(htv.cluster_mean_diff(ms, n_boot=500, seed=seed))
        if max_sp < 99:
            st["ci95_pp"] = None
            st["z"] = None
            st["p_two_sided"] = None
            st["p_tost_025"] = None
            st["p_tost_050"] = None
            st["bf01_pos_050"] = None
            st["descriptive_only_note"] = (
                "Order-dependent sp>=3 page removal applied prior to baseline pairing without re-filtering under "
                "random page order; diff_pp is a descriptive sensitivity diagnostic only (CI/z/p/TOST/BF omitted)."
            )
        return st

    h1_sp_diag = {
        "lag1_378fb93_orig": eval_lag_378(1, 99, 611),
        "lag1_378fb93_sp_lt3": eval_lag_378(1, 3, 612),
        "lag3_378fb93_orig": eval_lag_378(3, 99, 613),
        "lag3_378fb93_sp_lt3": eval_lag_378(3, 3, 614),
    }

    return {
        "exclusion_scope_note": (
            "378fb93 historical baseline residual diagnostics matching video_stats_bundle.json "
            "(does NOT apply the post-hoc 6-page audited_exclusions.py ID filter; see top-level era blocks for 6-page-excluded results)."
        ),
        "h3_multi_round_dispersion_378fb93": disp_378,
        "h2_same_page_without_replacement": h2_per_lv,
        "h1_within_round_sp_lock_sensitivity": h1_sp_diag,
    }


def build_p_audit_summary(
    commit_sha: str,
    inv: dict[str, Any],
    b_all: dict[str, Any],
    b_post: dict[str, Any],
    c_all: dict[str, Any],
    c_post: dict[str, Any],
    rc_all: dict[str, Any],
    rc_post: dict[str, Any],
    era_all: dict[str, Any],
    era_post: dict[str, Any],
) -> dict[str, Any]:
    h2_all_s03 = b_all["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["slots_0_to_3_excl_miracle_slot"]
    h2_post_s03 = b_post["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["slots_0_to_3_excl_miracle_slot"]
    prng_all_s03 = c_all["prng_tier_reversal"]["L5_T5"]["slots_0_to_3_excl_miracle_and_dup"]
    prng_post_s03 = c_post["prng_tier_reversal"]["L5_T5"]["slots_0_to_3_excl_miracle_and_dup"]

    return {
        "canonical_commit": commit_sha,
        "canonical_data_baseline": "378fb93",
        "multiple_testing_counts_378fb93": inv["multiple_testing_summary"],
        "headline_verdict": (
            "On the 378fb93+ canonical pipeline, all formerly significant comment-challenge tests are p > 0.05 "
            "(0/9 in ALL, 0/9 in Post-12.2), and H4 same-vs-diff and H4 shop-cross-link are non-significant "
            "(p=0.982 / 0.299 ALL; p=0.755 / 0.465 Post-12.2). Remaining raw p < 0.05 items in the selected "
            "exploratory fields of the five legacy result files are compatible with opposite-direction/negative "
            "fluctuations, cross-round pool drift and measurement sensitivity residuals, or nominal multiple-testing "
            "fluctuations (without decomposing individual causal contributions), and do not support fixed per-round "
            "personal card packs or short-term positive card waves."
        ),
        "resolved_in_378fb93": {
            "early_r1_r5_lag1": {
                "before_2496696": "ALL -0.165 pp (p=0.0051); Post-12.2 -0.231 pp (p=0.0129)",
                "after_378fb93": {
                    "all_diff_pp": c_all["early_vs_late_lag1"]["early_r1_r5"]["diff_pp"],
                    "all_p": c_all["early_vs_late_lag1"]["early_r1_r5"]["p_two_sided"],
                    "post_diff_pp": c_post["early_vs_late_lag1"]["early_r1_r5"]["diff_pp"],
                    "post_p": c_post["early_vs_late_lag1"]["early_r1_r5"]["p_two_sided"],
                },
                "root_cause": "Bug #8 stuck-round OCR collapse (76.1% ALL / 82.3% Post weight came from >180s collapsed blocks incl. impossible L5/L6 at R1-R5); negative direction already opposed card wave.",
            },
            "h4_shop_cross_link": {
                "before_2496696": "ALL +1.726 pp (p=0.024, T4 +2.92 pp p=0.008); Post-12.2 +0.510 pp (p=0.659)",
                "after_378fb93": {
                    "all_diff_pp": b_all["hypotheses"]["h4_triple_merge_rewards"]["shop_cross_link"]["diff_pp"],
                    "all_p": b_all["hypotheses"]["h4_triple_merge_rewards"]["shop_cross_link"]["p_two_sided"],
                    "post_diff_pp": b_post["hypotheses"]["h4_triple_merge_rewards"]["shop_cross_link"]["diff_pp"],
                    "post_p": b_post["hypotheses"]["h4_triple_merge_rewards"]["shop_cross_link"]["p_two_sided"],
                },
                "root_cause": "Bug #8 frozen-round collisions: 90.7-95.4% of T3/T4/T5 'same-round' pairs were >300s apart (median 19-22 min!). Aligning rewards to true_round_seq shifts the pooled cross-link difference negative (-2.164 pp, p=0.299; remaining ALL T3 -7.38 pp p=0.046 is negative on tiny N1=101, m=22).",
            },
            "h4_same_vs_diff_round_t5": {
                "before_2496696": "ALL T5 +1.355 pp (p=0.0141); pooled +0.421 pp (p=0.228)",
                "after_378fb93": {
                    "all_pooled_diff_pp": b_all["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["diff_pp"],
                    "all_pooled_p": b_all["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["p_two_sided"],
                    "all_t5_diff_pp": b_all["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["per_stratum"]["5"]["diff_pp"],
                    "all_t5_p": b_all["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["per_stratum"]["5"]["p_two_sided"],
                    "post_pooled_diff_pp": b_post["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["diff_pp"],
                    "post_pooled_p": b_post["hypotheses"]["h4_triple_merge_rewards"]["same_vs_diff_round"]["p_two_sided"],
                },
                "root_cause": "Bug #9 confirm-buy UI overlay ('确认购买'/'确买'/'购买') misread as fake DIY operator bypassed exact-frozenset dedup, creating fake 66.7%-overlap pairs 8-15s later.",
            },
            "prng_l5_t5_tier_reversal": {
                "before_2496696": "ALL +0.407 pp (p=0.0507); Post-12.2 +0.777 pp (p=0.0360) [positive, opposite to reversal]",
                "after_378fb93": {
                    "all_5slots_diff_pp": c_all["prng_tier_reversal"]["L5_T5"]["diff_pp"],
                    "all_5slots_p": c_all["prng_tier_reversal"]["L5_T5"]["p_two_sided"],
                    "all_slots0_3_diff_pp": prng_all_s03["diff_pp"],
                    "all_slots0_3_p": prng_all_s03["p_two_sided"],
                    "post_5slots_diff_pp": c_post["prng_tier_reversal"]["L5_T5"]["diff_pp"],
                    "post_5slots_p": c_post["prng_tier_reversal"]["L5_T5"]["p_two_sided"],
                    "post_slots0_3_diff_pp": prng_post_s03["diff_pp"],
                    "post_slots0_3_p": prng_post_s03["p_two_sided"],
                },
                "root_cause": "Positive (opposite to negative-reversal claim); excluding Slot-4 & duplicate-slot transitions yields non-significant differences in both eras (ALL +0.054 pp p=0.847; Post-12.2 +0.692 pp p=0.163).",
            },
            "h2_same_page_dup": {
                "slot_rule": "all_eligible_slots_up_to_5 (not restricted to full 5-slot pages; see strict_5slot_same_round_cross_page_audit below)",
                "comparison": "same_page_cross_slot_vs_exact_pooled_slot_permutation_within_match_level",
                "all_5slots_diff_pp": b_all["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["diff_pp"],
                "all_5slots_p": b_all["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["p_two_sided"],
                "all_slots0_3_diff_pp": h2_all_s03["diff_pp"],
                "all_slots0_3_p": h2_all_s03["p_two_sided"],
                "post_5slots_diff_pp": b_post["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["diff_pp"],
                "post_5slots_p": b_post["hypotheses"]["h2_same_page_pack"]["same_page_dup"]["p_two_sided"],
                "post_slots0_3_diff_pp": h2_post_s03["diff_pp"],
                "post_slots0_3_p": h2_post_s03["p_two_sided"],
                "strict_5slot_same_round_cross_page_audit": {
                    "comparison": "strict_full_5slot_same_page_cross_slot_vs_same_round_cross_page_cross_slot",
                    "all_diff_pp": era_all["same_page_audit"]["within_page_vs_samernd_crossslot"]["diff_pp"],
                    "all_p_wald": era_all["same_page_audit"]["within_page_vs_samernd_crossslot"]["p_two_sided"],
                    "post_diff_pp": era_post["same_page_audit"]["within_page_vs_samernd_crossslot"]["diff_pp"],
                    "post_p_wald": era_post["same_page_audit"]["within_page_vs_samernd_crossslot"]["p_two_sided"],
                },
                "theory_fresh_norep_pp": rc_all["h2_same_page_without_replacement"]["ALL"]["level_weighted_theory_fresh_norep_shift_pp"],
                "theory_depl25_norep_pp": rc_all["h2_same_page_without_replacement"]["ALL"]["level_weighted_theory_depl25_norep_shift_pp"],
                "root_cause": "Negative (anti-pack); direction and magnitude are close to single-page without-replacement draw shift -(1-sum p^2)/(N-1), and excluding Slot-4 yields -0.059 pp (p=0.229) ALL / +0.106 pp (p=0.260) Post-12.2.",
            },
        },
        "remaining_residuals_in_378fb93": {
            "h3_multi_round_dispersion": {
                "all_378fb93": rc_all["h3_multi_round_dispersion_378fb93"]["default_378fb93_true_round"],
                "all_clean_span_drop_frozen": rc_all["h3_multi_round_dispersion_378fb93"]["clean_span_le2400s_and_drop_frozen"],
                "all_adj_dr1_vs_far_dr_ge3": {
                    "adj_dr1": rc_all["h3_multi_round_dispersion_378fb93"]["clean_single_match_span_le2400s"].get("adjacent_dr1_pairs"),
                    "far_dr_ge3": rc_all["h3_multi_round_dispersion_378fb93"]["clean_single_match_span_le2400s"].get("far_dr_ge3_pairs"),
                },
                "post_378fb93": rc_post["h3_multi_round_dispersion_378fb93"]["default_378fb93_true_round"],
                "post_clean_span_drop_frozen": rc_post["h3_multi_round_dispersion_378fb93"]["clean_span_le2400s_and_drop_frozen"],
                "pure_random_4p_mc": rc_all["h3_multi_round_dispersion_378fb93"].get("pure_random_4p_mc_no_personal_pack"),
                "root_cause": "Descriptive sensitivity diagnostics restricting span <=2,400s and dropping order-dependent within-round same-slot duplicates shrink excess dispersion to +0.0291 (51 ALL blocks) / +0.0409 (19 Post blocks) while altering the sample (p omitted on drop_same_pos branches because slot-level permutation does not re-apply order-dependent removal); adjacent rounds (|dr|=1) show no detected excess whereas |dr|>=3 shows excess (no formal difference-of-p test performed).",
            },
            "h1_within_level_vs_within_round": {
                "within_level_pooled_1_3_all": compact_stat(b_all["hypotheses"]["h1_card_wave"]["within_level"]["pooled_lag_1_3"]),
                "within_round_pooled_1_3_all": compact_stat(b_all["hypotheses"]["h1_card_wave"]["within_round"]["pooled_lag_1_3"]),
                "within_round_lag1_sp_diag_all": rc_all["h1_within_round_sp_lock_sensitivity"],
                "within_round_lag1_sp_diag_post": rc_post["h1_within_round_sp_lock_sensitivity"],
                "root_cause": "Restricting to the same reconstructed round shrinks Lag 1-3 pooled diff to +0.001 pp (ALL, p=0.941) / +0.022 pp (Post, p=0.359); shared-pool drift is a candidate explanation. The 10 lags reuse overlapping pages and individual lags show nominal fluctuations while Lag 1-3 passes +-0.25 pp equivalence.",
            },
            "h3_strata_subcells": {
                "all_l6": compact_stat(b_all["hypotheses"]["h3_per_round_pack"]["same_vs_next_round"]["per_stratum"]["6"]),
                "post_l6": compact_stat(b_post["hypotheses"]["h3_per_round_pack"]["same_vs_next_round"]["per_stratum"]["6"]),
                "root_cause": "Among 6 levels + 18 (level x lag) exploratory sub-cells, ALL L6 (+0.234 pp, nominal p=0.020) drops to +0.048 pp (p=0.725) on Slots 0..3 and is -0.051 pp (p=0.80) in Post-12.2.",
            },
            "near20_curve": {
                "root_cause": "Filtering same-slot repeats and shortening sequence span (<=1200s, excluding the 6 audited non-ordinary rolls) gives descriptive k=20 diffs of ALL +0.047 / Post -0.035 (p omitted because order-dependent same_pos<2 filtering is not re-applied after shuffling; separate contributions of locked shops vs cross-round drift are not partitioned).",
            },
        },
    }


def main() -> None:
    t0 = time.time()
    try:
        commit_sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit_sha = "unknown"
    print(f"[1/5] Scanning canonical results (HEAD={commit_sha}) ...", flush=True)
    inventory = scan_canonical_results()

    print("[2/5] Loading dual-era gamedata & computing theoretical pool benchmarks ...", flush=True)
    gd = htv.build_dual_era_gamedata(V311_DIR, V31_DIR)
    theo_bench = compute_theoretical_pool_benchmarks(gd)

    print("[3/5] Loading canonical 378fb93 ALL (1,074) & POST_1202 (346) via assign_true_round_seq ...", flush=True)
    ctx_all = load_canonical_378fb93_era("all", gd)
    ctx_post = load_canonical_378fb93_era("post1202", gd)
    b_all = json.loads((RES_DIR / "video_stats_bundle.json").read_text(encoding="utf-8"))
    b_post = json.loads((RES_DIR / "video_stats_bundle_post1202.json").read_text(encoding="utf-8"))
    c_all = json.loads((RES_DIR / "comment_challenge_checks.json").read_text(encoding="utf-8"))
    c_post = json.loads((RES_DIR / "comment_challenge_checks_post1202.json").read_text(encoding="utf-8"))

    print("[4/5] Computing V5 dual-era blocks (excl-1, verified same-page, 5-slot, near20) ...", flush=True)
    era_all = compute_era_v5_block(ctx_all, gd, theo_bench, b_all)
    era_post = compute_era_v5_block(ctx_post, gd, theo_bench, b_post)

    print("[5/5] Running 378fb93 residual forensics (H3 dispersion + MC, H2 no-rep, H1 sp-lock) ...", flush=True)
    rc_all = run_378fb93_residual_diagnostics(ctx_all, gd, theo_bench, run_mc=True)
    rc_post = run_378fb93_residual_diagnostics(ctx_post, gd, theo_bench, run_mc=False)

    p_summary = build_p_audit_summary(commit_sha, inventory, b_all, b_post, c_all, c_post, rc_all, rc_post, era_all, era_post)
    theo_serializable = {k: v for k, v in theo_bench.items() if k != "theo_mult_arrays"}

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "canonical_repo": "slvhf/stronghold-poll-data-analysis",
        "canonical_commit": commit_sha,
        "canonical_data_baseline": "378fb93",
        # Exact top-level schema expected by downstream consumers:
        "all": era_all,
        "post_1202": era_post,
        "p_audit_summary": p_summary,
        # Full audit appendix tables:
        "inventory_p_lt_006": inventory,
        "theoretical_pool_benchmarks": theo_serializable,
        "root_cause_diagnostics": {"all": rc_all, "post_1202": rc_post},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(round_floats(out, 5), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} (HEAD={commit_sha}) in {time.time() - t0:.1f}s!", flush=True)

    # Concise verification printout
    for ek in ("all", "post_1202"):
        d = out[ek]
        sp = d["same_page_audit"]
        su = d["slot_uniformity"]
        wc = sp["within_page_vs_samernd_crossslot"]
        wp = d["whole_pool_excl_k_bounds"]
        meta = d["per_tier_excl1_combined_meta"]
        print(f"\n================ {ek.upper()} ({d['n_matches']} matches, {d['n_rolls']:,} rolls, {d['n_strict_dedup_rewards']:,} rewards) ================")
        print(f"  Same-page verified (N={sp['n_pages_verified']:,}, excl {sp['n_excluded_audited_special_or_cv']}): {sp['hist_verified']}")
        print(f"  Within-page vs same-rnd cross-slot: {wc['within_page_pair_pct']:.4f}% vs {wc['samernd_crossslot_pair_pct']:.4f}% | ratio={wc['ratio']} diff={wc['diff_pp']:+.4f}pp CI={wc['ci95_pp']} p={wc['p_two_sided']}")
        def _fmt_f(val, fmt: str = ".4f"):
            return format(val, fmt) if val is not None else "NA"
        def _fmt_su(u_blk):
            lk = u_blk["slot4_vs_slots0_3_miracle_leak_check"]
            return (
                f"{u_blk['rates_pct']} (p5_chi2_nom={u_blk['p_value']}, p4={u_blk['slots_0_to_3_excl_miracle_slot']['p_value']}, "
                f"s4_vs_03={_fmt_f(lk.get('diff_pp'), '+.2f')}pp p_page_paired_match_clustered={_fmt_f(lk.get('p_page_paired_match_clustered'))} p_fisher_nominal={_fmt_f(lk.get('p_fisher'))})"
            )
        print(f"  5-Slot Uniformity: L5_T5={_fmt_su(su['L5_T5'])} | L6_T6={_fmt_su(su['L6_T6'])}")
        print(f"  Whole-pool H3 (diff={wp['h3_same_vs_next_diff_pp']:+.3f}pp SE={wp['h3_same_vs_next_se_pp']:.3f} CI={wp['h3_same_vs_next_ci95_pp']}): upper95 k(Keff={wp['implied_copyweighted_keff']})={wp['upper95_max_excluded_ops_copyweighted_keff']}, k(K75)={wp['upper95_max_excluded_ops_nominal_K75']}")
        print(f"  Per-tier excl-1 (378fb93 true_round_seq, clean_baseline, combined T1..T5 p={_fmt_f(meta.get('p_reject_excl1_every_tier'), '.3e')}, rej={meta['n_tiers_individually_rejecting_excl1_at_005']}/6):")
        for tk in ("T1", "T2", "T3", "T4", "T5", "T6"):
            v = d["per_tier_excl1_blacklist_test"].get(tk, {})
            if v.get("status") != "ok":
                print(f"    {tk}: status={v.get('status', 'missing')} N1={v.get('N_same_rnd')} N2={v.get('N_next_rnd')}")
            else:
                print(f"    {tk}: N1={v['N_same_rnd']:5d} N2={v['N_next_rnd']:5d} | same={v['same_rnd_within_tier_pct']:5.2f}% next={v['next_rnd_within_tier_pct']:5.2f}% | diff={v['diff_pp']:+.3f}pp CI={v['ci95_pp']} | pred1=+{v['predicted_excl1_op_pp']:.3f}pp p_rej1={_fmt_f(v.get('p_reject_excl1_op'), '.5f')} k_u95={v['upper95_max_excluded_ops_in_tier']}")
        print("  H4 Reward excl-1 (378fb93 clean rewards, descriptive_uncalibrated):")
        for tk, v in d["h4_reward_per_tier_excl1"].items():
            print(f"    {tk}: N1={v['N_same_rnd']:5d} N2={v['N_diff_rnd']:5d} | diff={v['diff_pp']:+.3f}pp CI={v['ci95_pp']} | pred1=+{v['predicted_excl1_op_pp']:.3f}pp p_nom_uncal={_fmt_f(v.get('p_reject_excl1_op_nominal_uncalibrated'), '.5f')} (desc_uncal)")
        rc = out["root_cause_diagnostics"][ek]
        hd = rc["h3_multi_round_dispersion_378fb93"]
        d0 = hd["default_378fb93_true_round"]
        df = hd["clean_span_le2400s_and_drop_frozen"]
        print(f"  H3 Disp 378fb93: orig={_fmt_f(d0.get('obs_mean'))} vs {_fmt_f(d0.get('null_mean'))} (p_paired={_fmt_f(d0.get('p_paired'))}, p_mc={_fmt_f(d0.get('p_match_clustered'))}, n={d0.get('n_blocks', 0)}) -> clean+drop_frz={_fmt_f(df.get('obs_mean'))} vs {_fmt_f(df.get('null_mean'))} (desc_only, n={df.get('n_blocks', 0)})")
        if "adjacent_dr1_pairs" in hd["clean_single_match_span_le2400s"]:
            a1 = hd["clean_single_match_span_le2400s"]["adjacent_dr1_pairs"]
            f3 = hd["clean_single_match_span_le2400s"]["far_dr_ge3_pairs"]
            print(f"    adj |dr|==1 (n={a1.get('n_pairs', 0)}): {_fmt_f(a1.get('obs_mean'))} vs {_fmt_f(a1.get('null_mean'))} (p_mc={_fmt_f(a1.get('p_match_clustered'))}, p_paired={_fmt_f(a1.get('p_paired'))}) | far |dr|>=3 (n={f3.get('n_pairs', 0)}): {_fmt_f(f3.get('obs_mean'))} vs {_fmt_f(f3.get('null_mean'))} (p_mc={_fmt_f(f3.get('p_match_clustered'))}, p_paired={_fmt_f(f3.get('p_paired'))})")
        hs = rc["h1_within_round_sp_lock_sensitivity"]
        print(f"  H1 sp<3 378fb93: Lag1 {_fmt_f(hs['lag1_378fb93_orig'].get('diff_pp'), '+.3f')}(p={_fmt_f(hs['lag1_378fb93_orig'].get('p_two_sided'))}) -> {_fmt_f(hs['lag1_378fb93_sp_lt3'].get('diff_pp'), '+.3f')}(desc) | Lag3 {_fmt_f(hs['lag3_378fb93_orig'].get('diff_pp'), '+.3f')}(p={_fmt_f(hs['lag3_378fb93_orig'].get('p_two_sided'))}) -> {_fmt_f(hs['lag3_378fb93_sp_lt3'].get('diff_pp'), '+.3f')}(desc)")
        n20 = d["near20_curve"]
        for k_n in ("primary_unbiased", "sensitivity_same_pos_filtered", "clean_single_match_span_le1200s_sp_lt2", "single_round_ge20d_unfiltered"):
            if n20[k_n]["n_sequences"] > 0:
                p2 = n20[k_n]["points"][1]; p10 = n20[k_n]["points"][9]; p20 = n20[k_n]["points"][19]
                f_p = lambda x: f"{x['p']:.3f}" if x["p"] is not None else "desc"
                print(f"  near20 {k_n:38s} (seqs={n20[k_n]['n_sequences']:3d}): k2={p2['diff']:+.3f}(p={f_p(p2)}) k10={p10['diff']:+.3f}(p={f_p(p10)}) k20={p20['diff']:+.3f}(p={f_p(p20)})")


if __name__ == "__main__":
    main()
