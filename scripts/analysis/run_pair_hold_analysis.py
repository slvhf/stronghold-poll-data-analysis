#!/usr/bin/env python3
"""
Deploy and run `_pair_hold_check.py` on `remote_worker`, then save the structured JSON report to
`video_prod/data/pair_hold_purchase_test.json`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_JSON = BASE_DIR / "data" / "pair_hold_purchase_test.json"

REMOTE_SCRIPT = r'''#!/usr/bin/env python3
"""
Empirical Purchase & Pair-Hold Verification on remote_worker (`*.snapshots.jsonl` + `dataset_mega_v3`).
Directly answers:
  "手上凑对子（已经买走 1 张 / 2 张同名干员）之后，商店会不会暗中压低第 2 张 / 第 3 张的刷出率，卡你合金？"

Reuses the exact `378fb93` canonical definitions:
  - dual-era gamedata (`act3autochess-v3_1_1` + `act3autochess-v3_1`)
  - canonicalize_dual_era_tables (unique operator name first, v31_to_canon fallback)
  - split_multimatch_vods
  - assign_true_round_seq
  - solve_exact_match_bans (5 active core bonds exact)
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r".")
DS_DIR = ROOT / "dataset_mega_v3"
SNAP_DIR = ROOT / "pipeline_run" / "extracted"
DATA_V311 = ROOT / "bundle_data" / "versions" / "act3autochess-v3_1_1"
DATA_V31 = ROOT / "bundle_data" / "versions" / "act3autochess-v3_1"
OUT_PATH = ROOT / "_pair_hold_purchase_test.json"

# ---------------------------------------------------------------------------
# Exact `378fb93` Dual-Era GameData, Canonicalization, Multimatch Split, Bans
# ---------------------------------------------------------------------------

def load_v311_gamedata(data_dir: Path) -> dict[str, Any]:
    cfg = json.load(open(data_dir / "config.json", encoding="utf-8"))
    bonds_raw = json.load(open(data_dir / "bonds.json", encoding="utf-8"))
    chess_raw = json.load(open(data_dir / "chess.json", encoding="utf-8"))

    core_bonds = sorted([k for k, v in bonds_raw.items() if v.get("isCore")])
    addon_bonds = sorted([k for k, v in bonds_raw.items() if not v.get("isCore")])
    ec = cfg["economy"]
    mult = int(ec.get("coopPoolMultiplier", 2))
    tier_copies = {int(k): int(v) * mult for k, v in ec["poolCopies"].items()}

    visible_ops: dict[str, dict[str, Any]] = {}
    for cid, c in chess_raw.items():
        if c.get("visible") and not c.get("isGolden") and not c.get("isDiy") and not c.get("isHidden"):
            cb = [b for b in (c.get("bonds") or []) if b in core_bonds]
            ab = [b for b in (c.get("bonds") or []) if b in addon_bonds]
            visible_ops[cid] = {
                "id": cid,
                "name": c["name"],
                "tier": int(c["tier"]),
                "copies_4p": tier_copies[int(c["tier"])],
                "bonds": list(c.get("bonds") or []),
                "core_bonds": cb,
                "addon_bonds": ab,
                "is_coreless": len(cb) == 0,
            }
    return {
        "core_bonds": core_bonds,
        "addon_bonds": addon_bonds,
        "tier_copies_4p": tier_copies,
        "visible_ops": visible_ops,
    }


def build_dual_era_gamedata(data_dir_v311: Path, data_dir_v31: Path) -> dict[str, Any]:
    gd311 = load_v311_gamedata(data_dir_v311)
    gd31 = load_v311_gamedata(data_dir_v31)
    name_to_v311 = {op["name"]: cid for cid, op in gd311["visible_ops"].items()}

    v31_to_canon: dict[str, str] = {}
    era_v31_ops: dict[str, dict[str, Any]] = {}
    merged_vis: dict[str, dict[str, Any]] = dict(gd311["visible_ops"])

    for old_id, op31 in gd31["visible_ops"].items():
        nm = op31["name"]
        canon_id = name_to_v311.get(nm, f"v31:{old_id}")
        v31_to_canon[old_id] = canon_id
        op_copy = dict(op31)
        op_copy["id"] = canon_id
        era_v31_ops[canon_id] = op_copy
        if canon_id not in merged_vis:
            merged_vis[canon_id] = op_copy

    gd311["visible_ops_v311_only"] = dict(gd311["visible_ops"])
    gd311["visible_ops"] = merged_vis
    gd311["v31_to_canon"] = v31_to_canon
    gd311["by_era"] = {
        "v3_1_1_post1202": gd311["visible_ops_v311_only"],
        "v3_1_pre1202": era_v31_ops,
    }
    name_counts = collections.Counter(op["name"] for op in merged_vis.values())
    gd311["uniq_name_to_id"] = {op["name"]: cid for cid, op in merged_vis.items() if name_counts[op["name"]] == 1}
    return gd311


def canonicalize_dual_era_tables(
    rolls: pd.DataFrame, draws: pd.DataFrame, gd: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    vmap = gd.get("v31_to_canon") or {}
    uniq_name_to_id = gd["uniq_name_to_id"]
    r = rolls.copy()
    d = draws.copy()

    def _canon_series(id_s: pd.Series, name_s: pd.Series | None, is_pre_mask: pd.Series) -> pd.Series:
        out = id_s.copy()
        if name_s is not None:
            mapped_by_name = name_s.map(uniq_name_to_id)
            has_nm = mapped_by_name.notna()
            out = out.where(~has_nm, mapped_by_name)
        else:
            has_nm = pd.Series(False, index=id_s.index)
        fallback = is_pre_mask & (~has_nm)
        if fallback.any() and vmap:
            out.loc[fallback] = out.loc[fallback].map(lambda v: vmap.get(v, v) if isinstance(v, str) else v)
        return out

    pre_r = (r["patch_era"] == "v3_1_pre1202") if "patch_era" in r.columns else pd.Series(False, index=r.index)
    for si in range(5):
        icol = f"slot{si}_op_id"
        ncol = f"slot{si}_op_name"
        if icol in r.columns:
            r[icol] = _canon_series(r[icol], r[ncol] if ncol in r.columns else None, pre_r)

    pre_d = (d["patch_era"] == "v3_1_pre1202") if "patch_era" in d.columns else pd.Series(False, index=d.index)
    if "op_id" in d.columns:
        d["op_id"] = _canon_series(d["op_id"], d["op_name"] if "op_name" in d.columns else None, pre_d)
    return r, d


def split_multimatch_vods(
    rolls: pd.DataFrame, draws: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[tuple[float, float, str]]], int]:
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).copy()
    r["orig_video_id"] = r["video_id"].astype(str)
    new_vid_by_roll: dict[Any, str] = {}
    vid_time_bounds: dict[str, list[tuple[float, float, str]]] = {}
    n_split_vods = 0

    for vid, grp in r.groupby("orig_video_id", sort=False):
        rnds = grp["round"].to_numpy()
        lvs = grp["shop_level"].to_numpy()
        ts = grp["t_sec"].to_numpy(dtype=np.float64)
        cids = grp["clean_roll_id"].to_numpy()
        seg_ids = np.zeros(len(grp), dtype=np.int32)
        cur_seg = 0
        for i in range(1, len(grp)):
            dr = int(rnds[i - 1]) - int(rnds[i])
            dl = int(lvs[i - 1]) - int(lvs[i])
            dt = float(ts[i] - ts[i - 1])
            has_next = (i + 1) < len(grp)
            sustained_r = (dr >= 5 and int(rnds[i]) <= 4) and (
                (has_next and int(rnds[i + 1]) <= 6 and int(lvs[i + 1]) <= 3) or dt >= 300.0
            )
            sustained_l = (dl >= 3 and int(lvs[i]) <= 2) and (
                (has_next and int(lvs[i + 1]) <= 3 and int(rnds[i]) <= 5) or (dt >= 300.0 and int(rnds[i]) <= 5)
            )
            if sustained_r or sustained_l or (dt >= 900.0 and int(rnds[i]) <= 3):
                cur_seg += 1
            seg_ids[i] = cur_seg

        if cur_seg == 0:
            for cid in cids:
                new_vid_by_roll[cid] = str(vid)
            vid_time_bounds[str(vid)] = [(float(ts.min()), float(ts.max()), str(vid))]
        else:
            n_split_vods += 1
            bounds = []
            for s in range(cur_seg + 1):
                mask = seg_ids == s
                m_vid = f"{vid}#m{s+1:02d}"
                for cid in cids[mask]:
                    new_vid_by_roll[cid] = m_vid
                bounds.append((float(ts[mask].min()), float(ts[mask].max()), m_vid))
            vid_time_bounds[str(vid)] = bounds

    r["match_id"] = r["clean_roll_id"].map(new_vid_by_roll)
    r["video_id"] = r["match_id"]
    d = draws.copy()
    d["video_id"] = d["clean_roll_id"].map(new_vid_by_roll).fillna(d["video_id"])
    return r, d, vid_time_bounds, n_split_vods


def assign_true_round_seq(rolls: pd.DataFrame) -> pd.DataFrame:
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True).copy()
    true_rnd_arr = np.zeros(len(r), dtype=np.int32)
    for vid, grp in r.groupby("video_id", sort=False):
        pos_idx = grp.index.to_numpy()
        rnds = grp["round"].to_numpy(dtype=np.int32)
        ts = grp["t_sec"].to_numpy(dtype=np.float64)
        evts = grp["event_type"].to_numpy()
        cur_tr = int(rnds[0]) if 1 <= int(rnds[0]) <= 16 else 1
        seg_tr = np.zeros(len(grp), dtype=np.int32)
        seg_tr[0] = cur_tr
        for i in range(1, len(grp)):
            dt = float(ts[i] - ts[i - 1])
            dr = int(rnds[i]) - int(rnds[i - 1])
            if 1 <= dr <= 3 and dt >= 25.0:
                cur_tr += dr
            elif str(evts[i]) == "round_start" and dt >= 30.0:
                cur_tr += 1
            elif dt >= 210.0:
                cur_tr += max(1, int(round(dt / 150.0)))
            elif dr != 0 and dt >= 45.0:
                cur_tr += 1
            seg_tr[i] = cur_tr
        true_rnd_arr[pos_idx] = seg_tr
    r["true_round_seq"] = true_rnd_arr
    return r


def solve_exact_match_bans(draws_df: pd.DataFrame, gd: dict[str, Any]) -> dict[str, dict[str, Any]]:
    core_set = set(gd["core_bonds"])
    by_era = gd["by_era"]
    era_lookups = {}
    for era_key, vis in by_era.items():
        era_lookups[era_key] = (
            vis,
            {cid: op["core_bonds"][0] for cid, op in vis.items() if len(op["core_bonds"]) == 1},
        )
    hi = draws_df[(draws_df["conf"] >= 0.85) & (~draws_df["is_diy"]) & (~draws_df["is_empty"])]
    solved: dict[str, dict[str, Any]] = {}
    for vid, grp in hi.groupby("video_id", sort=False):
        era = str(grp["patch_era"].iloc[0]) if "patch_era" in grp.columns else "v3_1_1_post1202"
        vis, op_single_core = era_lookups.get(era, era_lookups["v3_1_1_post1202"])
        by_core: dict[str, set[str]] = collections.defaultdict(set)
        core_draws = collections.Counter()
        for oid in grp["op_id"].dropna():
            if oid in op_single_core:
                b = op_single_core[oid]
                by_core[b].add(oid)
                core_draws[b] += 1
        ranked_core = sorted(core_set, key=lambda b: (len(by_core[b]), core_draws[b]), reverse=True)
        if len(by_core[ranked_core[4]]) >= 3 and len(by_core[ranked_core[5]]) <= 1:
            active_core = set(ranked_core[:5])
            active_core_ops_by_tier: dict[int, list[str]] = collections.defaultdict(list)
            for cid, op in vis.items():
                if (not op["is_coreless"]) and any(b in active_core for b in op["core_bonds"]):
                    active_core_ops_by_tier[int(op["tier"])].append(cid)
            solved[str(vid)] = {
                "patch_era": era,
                "active_core": sorted(active_core),
                "active_core_ops_by_tier": {t: sorted(v) for t, v in active_core_ops_by_tier.items()},
                "active_core_ops_set": set().union(*active_core_ops_by_tier.values()) if active_core_ops_by_tier else set(),
            }
    return solved


def parse_bool_mask(val: Any) -> list[bool]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        raw = list(val)
    elif isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                raw = json.loads(s)
            except Exception:
                raw = []
        elif "|" in s:
            raw = s.split("|")
        elif s:
            raw = [s]
        else:
            raw = []
    else:
        raw = []
    return [bool(x) if isinstance(x, bool) else (x != 0 if isinstance(x, (int, float)) else str(x).strip().lower() in ("1", "true", "t", "yes")) for x in raw]


# ---------------------------------------------------------------------------
# Multiprocess High-Precision Self-Purchase Extractor from `*.snapshots.jsonl`
# ---------------------------------------------------------------------------

def _extract_purchases_worker(task: tuple[str, str, list[tuple[float, float, str]], dict[str, str], dict[str, str], dict[str, int]]) -> dict[str, Any]:
    vid, patch_era, bounds, uniq_name_to_id, v31_to_canon, vis_op_tiers = task
    fp = SNAP_DIR / f"{vid}.snapshots.jsonl"
    qc = {
        "n_snaps": 0,
        "buy_only_total": 0,
        "buy_only_rejected_changed_occ": 0,
        "buy_only_rejected_all_blank": 0,
        "blink_back_rejected": 0,
        "low_conf_or_non_vis_skipped": 0,
        "char_buys_accepted": 0,
        "char_buys_with_confirm_overlay": 0,
        "char_buys_funds_both_present": 0,
        "char_buys_funds_decreased": 0,
        "char_buys_funds_zero_delta": 0,
        "char_buys_funds_increased": 0,
        "funds_non_null_snaps": 0,
    }
    purchases: list[tuple[str, float, str, int, int, float]] = []
    if not fp.exists():
        return {"vid": vid, "qc": qc, "purchases": purchases}

    with open(fp, "r", encoding="utf-8") as fh:
        snaps = [json.loads(ln) for ln in fh if ln.strip()]
    qc["n_snaps"] = len(snaps)
    is_pre = (patch_era == "v3_1_pre1202")

    def canon_op(oid: Any, name: Any) -> str | None:
        nm = str(name or "").strip()
        if nm and nm in uniq_name_to_id:
            cid = uniq_name_to_id[nm]
            return cid if cid in vis_op_tiers else None
        s = str(oid or "").strip()
        if is_pre and s in v31_to_canon:
            s = v31_to_canon[s]
        return s if s in vis_op_tiers else None

    def assign_match(t_val: float) -> str:
        if len(bounds) == 1:
            return bounds[0][2]
        for idx_b, (t_lo, t_hi, mv) in enumerate(bounds):
            cutoff = 0.5 * (t_hi + bounds[idx_b + 1][0]) if idx_b + 1 < len(bounds) else float("inf")
            if t_val <= cutoff:
                return mv
        return bounds[-1][2]

    # Segment snapshots into shop pages (reset on round_start / manual_refresh / free_refresh / level_up_expand)
    pages: list[list[dict[str, Any]]] = []
    cur_page: list[dict[str, Any]] = []
    for s in snaps:
        if s.get("funds") is not None:
            qc["funds_non_null_snaps"] += 1
        ev = s.get("event_type")
        if ev in ("unknown_transition", "reward_offer"):
            continue
        if not cur_page or ev in ("round_start", "manual_refresh", "free_refresh", "level_up_expand"):
            if cur_page:
                pages.append(cur_page)
            cur_page = [s]
        else:
            cur_page.append(s)
    if cur_page:
        pages.append(cur_page)

    for pg in pages:
        if len(pg) < 2:
            continue
        base_k = pg[0].get("k_slots")
        # Track canonical initial/best-conf card in each slot, plus whether it ever saw CONFIRM_BUY
        page_slots: dict[int, dict[str, Any]] = {}
        saw_confirm: set[int] = set()
        for sl in pg[0].get("slots", []):
            st = sl.get("status")
            if st in ("OCCUPIED", "CONFIRM_BUY") and sl.get("id"):
                page_slots[int(sl["slot_idx"])] = sl
                if st == "CONFIRM_BUY":
                    saw_confirm.add(int(sl["slot_idx"]))

        prev_s = pg[0]
        for i in range(1, len(pg)):
            s = pg[i]
            ev = s.get("event_type")
            if s.get("k_slots") != base_k:
                continue
            slots = s.get("slots", [])
            if ev == "confirm_buy_overlay":
                for sl in slots:
                    si = int(sl["slot_idx"])
                    if sl.get("status") == "CONFIRM_BUY":
                        saw_confirm.add(si)
                        if sl.get("id") and (si not in page_slots or float(sl.get("conf") or 0) > float(page_slots[si].get("conf") or 0)):
                            page_slots[si] = sl
                prev_s = s
                continue
            if ev in ("duplicate_same_shop", "freeze_toggle"):
                for sl in slots:
                    si = int(sl["slot_idx"])
                    if sl.get("status") == "OCCUPIED" and sl.get("id") and si in page_slots:
                        if float(sl.get("conf") or 0) > float(page_slots[si].get("conf") or 0):
                            page_slots[si] = sl
                continue
            if ev != "buy_only":
                continue

            qc["buy_only_total"] += 1
            emptied: list[tuple[int, dict[str, Any]]] = []
            changed_occ = 0
            kept_occ = 0
            for sl in slots:
                si = int(sl["slot_idx"])
                st = sl.get("status")
                if si in page_slots:
                    old = page_slots[si]
                    if st == "EMPTY":
                        emptied.append((si, old))
                    elif st in ("OCCUPIED", "CONFIRM_BUY"):
                        if sl.get("id") == old.get("id"):
                            kept_occ += 1
                        else:
                            changed_occ += 1

            if changed_occ > 0:
                qc["buy_only_rejected_changed_occ"] += 1
                prev_s = s
                continue

            f_prev = prev_s.get("funds")
            f_cur = s.get("funds")
            funds_dec = (f_prev is not None and f_cur is not None and (f_prev - f_cur) >= 1)

            # Reject suspicious all-blank shop transitions (>=3 emptied with 0 remaining slots and no funds drop)
            if len(emptied) >= 3 and kept_occ == 0 and not funds_dec:
                qc["buy_only_rejected_all_blank"] += 1
                prev_s = s
                continue

            # Lookahead blink-back guard: if slot si reappears OCCUPIED/CONFIRM_BUY with same id later on THIS SAME page,
            # then it was a transient cursor occlusion, NOT a buy!
            ts_buy = float(s["ts_sec"])
            m_id = assign_match(ts_buy)
            for si, old in emptied:
                reappeared = False
                for j in range(i + 1, len(pg)):
                    for fut_sl in pg[j].get("slots", []):
                        if int(fut_sl["slot_idx"]) == si and fut_sl.get("status") in ("OCCUPIED", "CONFIRM_BUY"):
                            if fut_sl.get("id") == old.get("id"):
                                reappeared = True
                            break
                    if reappeared:
                        break
                if reappeared:
                    qc["blink_back_rejected"] += 1
                    continue

                # Consume slot so it cannot be double-counted on subsequent buy_only events on same page
                page_slots.pop(si, None)

                # Only operator slots (slot_idx >= 1) with high-conf built-in visible op
                if si < 1 or old.get("is_diy") or old.get("is_backup"):
                    continue
                conf_val = float(old.get("conf") or 0.0)
                cid = canon_op(old.get("id"), old.get("name"))
                if cid is None or conf_val < 0.80:
                    qc["low_conf_or_non_vis_skipped"] += 1
                    continue

                tier_val = vis_op_tiers[cid]
                qc["char_buys_accepted"] += 1
                if si in saw_confirm:
                    qc["char_buys_with_confirm_overlay"] += 1
                if f_prev is not None and f_cur is not None:
                    qc["char_buys_funds_both_present"] += 1
                    df = int(f_prev) - int(f_cur)
                    if df >= 1:
                        qc["char_buys_funds_decreased"] += 1
                    elif df == 0:
                        qc["char_buys_funds_zero_delta"] += 1
                    else:
                        qc["char_buys_funds_increased"] += 1

                purchases.append((m_id, ts_buy, cid, tier_val, 1 if si in saw_confirm else 0, conf_val))
            prev_s = s

    return {"vid": vid, "qc": qc, "purchases": purchases}


# ---------------------------------------------------------------------------
# Cluster-Robust Mantel-Haenszel & Ratio Bootstrap Inference
# ---------------------------------------------------------------------------

def mh_ratio_cluster_boot(
    match_cells: dict[str, dict[Any, tuple[float, float, float, float]]],
    # match_id -> {stratum_key: (y_num, e_num, y_den, e_den)}
    theo_ratio: float,
    n_boot: int = 1000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """
    Exact Mantel-Haenszel pooled rate ratio RR = rate_num / rate_den across strata
    (e.g., (op_id, round_bin) or (match_id, shop_level)), with Match-Cluster Bootstrap
    resampling entire matches with replacement.
    """
    matches = sorted(match_cells.keys())
    m = len(matches)
    if m < 5:
        return {"error": "too_few_matches", "n_matches": m}

    # Map strata to integer indices for fast vectorized bootstrap
    strata_set: set[Any] = set()
    for d in match_cells.values():
        strata_set.update(d.keys())
    strata = sorted(strata_set, key=str)
    s_to_i = {s: idx for idx, s in enumerate(strata)}
    S = len(strata)

    # Sparse per-match arrays: store list of (s_idx, yn, en, yd, ed) per match for fast summation
    # Even faster: if S <= 2500 and m <= 1200, dense float64 [m, S] is tiny (~15MB) OR sparse CSR!
    # Use sparse COO -> dense per-stratum totals for point est, and dense/chunked bootstrap
    yn_tot = np.zeros(S, dtype=np.float64)
    en_tot = np.zeros(S, dtype=np.float64)
    yd_tot = np.zeros(S, dtype=np.float64)
    ed_tot = np.zeros(S, dtype=np.float64)

    # Store per-match compact tuples
    m_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in matches:
        d = match_cells[k]
        if not d:
            m_rows.append((np.empty(0, np.int32), np.empty(0), np.empty(0), np.empty(0), np.empty(0)))
            continue
        idxs = np.fromiter((s_to_i[sk] for sk in d.keys()), dtype=np.int32, count=len(d))
        vals = np.array(list(d.values()), dtype=np.float64)
        yn_v, en_v, yd_v, ed_v = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
        yn_tot[idxs] += yn_v
        en_tot[idxs] += en_v
        yd_tot[idxs] += yd_v
        ed_tot[idxs] += ed_v
        m_rows.append((idxs, yn_v, en_v, yd_v, ed_v))

    # Keep only informative strata that have BOTH en_tot > 0 and ed_tot > 0
    keep = (en_tot > 0) & (ed_tot > 0)
    if not np.any(keep):
        return {"error": "no_overlapping_strata", "n_matches": m}

    keep_map = np.full(S, -1, dtype=np.int32)
    keep_map[keep] = np.arange(int(keep.sum()), dtype=np.int32)
    Sk = int(keep.sum())

    yn_k = yn_tot[keep]
    en_k = en_tot[keep]
    yd_k = yd_tot[keep]
    ed_k = ed_tot[keep]
    denom_k = en_k + ed_k
    mh_num = float(np.sum(yn_k * ed_k / denom_k))
    mh_den = float(np.sum(yd_k * en_k / denom_k))
    if mh_den <= 0:
        return {"error": "zero_mh_denom", "n_matches": m}

    rr_obs = mh_num / mh_den
    raw_hits_num = float(yn_k.sum())
    raw_exp_num = float(en_k.sum())
    raw_hits_den = float(yd_k.sum())
    raw_exp_den = float(ed_k.sum())

    # Build dense [m, Sk] for blazing-fast numpy matrix-multiply bootstrap!
    # (Sk is at most ~600 (op_id x 5 round bins), m <= 900 -> 600*900*8 bytes = 4.3 MB!)
    Yn = np.zeros((m, Sk), dtype=np.float64)
    En = np.zeros((m, Sk), dtype=np.float64)
    Yd = np.zeros((m, Sk), dtype=np.float64)
    Ed = np.zeros((m, Sk), dtype=np.float64)
    for mi, (idxs, yn_v, en_v, yd_v, ed_v) in enumerate(m_rows):
        if len(idxs) == 0:
            continue
        mapped = keep_map[idxs]
        ok = mapped >= 0
        if np.any(ok):
            mk = mapped[ok]
            Yn[mi, mk] = yn_v[ok]
            En[mi, mk] = en_v[ok]
            Yd[mi, mk] = yd_v[ok]
            Ed[mi, mk] = ed_v[ok]

    rng = np.random.default_rng(seed)
    # Generate multinomial match weights W of shape (n_boot, m)
    # Chunked matmul W @ Yn -> (chunk, Sk)
    boot_rr = np.empty(n_boot, dtype=np.float64)
    chunk = 200
    for b0 in range(0, n_boot, chunk):
        bc = min(chunk, n_boot - b0)
        draw_idx = rng.integers(0, m, size=(bc, m))
        W = np.zeros((bc, m), dtype=np.float64)
        for r_i in range(bc):
            W[r_i] = np.bincount(draw_idx[r_i], minlength=m)
        bYn = W @ Yn
        bEn = W @ En
        bYd = W @ Yd
        bEd = W @ Ed
        bDen = bEn + bEd
        valid = bDen > 0
        num_b = np.sum(np.where(valid, bYn * bEd / np.where(valid, bDen, 1.0), 0.0), axis=1)
        den_b = np.sum(np.where(valid, bYd * bEn / np.where(valid, bDen, 1.0), 0.0), axis=1)
        boot_rr[b0:b0 + bc] = np.where(den_b > 0, num_b / np.where(den_b > 0, den_b, 1.0), np.nan)

    boot_rr = boot_rr[np.isfinite(boot_rr) & (boot_rr > 0)]
    if len(boot_rr) < 50:
        return {"error": "boot_failed", "n_matches": m}

    se_rr = float(np.std(boot_rr, ddof=1))
    ci95 = [float(np.percentile(boot_rr, 2.5)), float(np.percentile(boot_rr, 97.5))]
    ci90 = [float(np.percentile(boot_rr, 5.0)), float(np.percentile(boot_rr, 95.0))]

    # Log-scale z-tests (better normal approx for ratios)
    log_boot = np.log(boot_rr)
    se_log = float(np.std(log_boot, ddof=1))
    z_vs_1 = float(math.log(max(1e-9, rr_obs)) / se_log) if se_log > 0 else 0.0
    p_vs_1 = float(2.0 * norm_sf(abs(z_vs_1)))
    z_vs_theo = float((math.log(max(1e-9, rr_obs)) - math.log(max(1e-9, theo_ratio))) / se_log) if se_log > 0 else 0.0
    p_vs_theo = float(2.0 * norm_sf(abs(z_vs_theo)))

    # One-sided test of "secret pair nerf >= 15% / 25% below official copyWeighted"
    # H0_nerf: rr <= theo_ratio * 0.85  => reject if rr significantly ABOVE theo * 0.85
    p_reject_nerf15 = float(norm_sf((math.log(max(1e-9, rr_obs)) - math.log(theo_ratio * 0.85)) / se_log)) if se_log > 0 else 1.0
    p_reject_nerf25 = float(norm_sf((math.log(max(1e-9, rr_obs)) - math.log(theo_ratio * 0.75)) / se_log)) if se_log > 0 else 1.0

    # Simple matched-rate summary
    return {
        "n_matches": m,
        "n_informative_strata": Sk,
        "hits_num": int(round(raw_hits_num)),
        "exp_num": round(raw_exp_num, 2),
        "hits_den": int(round(raw_hits_den)),
        "exp_den": round(raw_exp_den, 2),
        "raw_rel_rate_num": round(raw_hits_num / max(1e-9, raw_exp_num), 4),
        "raw_rel_rate_den": round(raw_hits_den / max(1e-9, raw_exp_den), 4),
        "mh_ratio": round(rr_obs, 4),
        "theo_copyweighted_ratio": round(theo_ratio, 4),
        "ratio_minus_theo": round(rr_obs - theo_ratio, 4),
        "ratio_pct_of_theo": round((rr_obs / theo_ratio) * 100.0, 2) if theo_ratio > 0 else None,
        "se_boot": round(se_rr, 4),
        "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
        "ci90": [round(ci90[0], 4), round(ci90[1], 4)],
        "z_vs_1": round(z_vs_1, 3),
        "p_vs_1": round(p_vs_1, 6),
        "z_vs_theo": round(z_vs_theo, 3),
        "p_vs_theo": round(p_vs_theo, 6),
        "p_reject_extra_15pct_nerf": round(p_reject_nerf15, 6),
        "p_reject_extra_25pct_nerf": round(p_reject_nerf25, 6),
    }


def simple_ratio_cluster_boot(
    per_match: dict[str, tuple[float, float, float, float]],
    theo_ratio: float,
    n_boot: int = 1000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Direct pooled ratio (Y_num/E_num) / (Y_den/E_den) with match-cluster bootstrap."""
    matches = sorted(per_match.keys())
    m = len(matches)
    if m < 5:
        return {"error": "too_few_matches", "n_matches": m}
    arr = np.array([per_match[k] for k in matches], dtype=np.float64)
    yn, en, yd, ed = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    En, Ed = float(en.sum()), float(ed.sum())
    Yn, Yd = float(yn.sum()), float(yd.sum())
    if En <= 0 or Ed <= 0 or Yd <= 0:
        return {"error": "empty_group", "n_matches": m}
    rn = Yn / En
    rd = Yd / Ed
    rr = rn / rd

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    bYn = yn[idx].sum(axis=1)
    bEn = en[idx].sum(axis=1)
    bYd = yd[idx].sum(axis=1)
    bEd = ed[idx].sum(axis=1)
    ok = (bEn > 0) & (bEd > 0) & (bYd > 0) & (bYn > 0)
    b_rr = (bYn[ok] / bEn[ok]) / (bYd[ok] / bEd[ok])
    se_rr = float(np.std(b_rr, ddof=1))
    se_log = float(np.std(np.log(b_rr), ddof=1))
    ci95 = [float(np.percentile(b_rr, 2.5)), float(np.percentile(b_rr, 97.5))]
    z_vs_1 = float(math.log(rr) / se_log) if se_log > 0 else 0.0
    p_vs_1 = float(2.0 * norm_sf(abs(z_vs_1)))
    z_vs_theo = float((math.log(rr) - math.log(theo_ratio)) / se_log) if se_log > 0 else 0.0
    p_vs_theo = float(2.0 * norm_sf(abs(z_vs_theo)))
    return {
        "n_matches": m,
        "hits_num": int(round(Yn)),
        "exp_num": round(En, 2),
        "hits_den": int(round(Yd)),
        "exp_den": round(Ed, 2),
        "rel_rate_num": round(rn, 4),
        "rel_rate_den": round(rd, 4),
        "ratio": round(rr, 4),
        "theo_copyweighted_ratio": round(theo_ratio, 4),
        "se_boot": round(se_rr, 4),
        "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
        "z_vs_1": round(z_vs_1, 3),
        "p_vs_1": round(p_vs_1, 6),
        "z_vs_theo": round(z_vs_theo, 3),
        "p_vs_theo": round(p_vs_theo, 6),
    }


def round_bin(trnd: int) -> int:
    if trnd <= 3:
        return 1
    if trnd <= 6:
        return 2
    if trnd <= 9:
        return 3
    if trnd <= 12:
        return 4
    return 5


# ---------------------------------------------------------------------------
# Era Analysis Runner
# ---------------------------------------------------------------------------

def run_era_analysis(
    era_name: str,
    rolls: pd.DataFrame,
    solved_bans: dict[str, dict[str, Any]],
    purchases_by_match: dict[str, list[tuple[float, str, int, int, float]]],
    gd: dict[str, Any],
    only_zero_mira_slots03: bool = False,
) -> dict[str, Any]:
    tier_caps: dict[int, int] = gd["tier_copies_4p"]
    vis_ops = gd["visible_ops"]

    # Filter to solved-ban matches in this era
    if era_name == "POST_1202":
        r = rolls[rolls["patch_era"] == "v3_1_1_post1202"].copy()
    else:
        r = rolls.copy()
    r = r[r["video_id"].isin(solved_bans.keys())].sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    # Pre-extract numpy arrays for fast iteration
    vids = r["video_id"].to_numpy()
    ts_arr = r["t_sec"].to_numpy(dtype=np.float64)
    trnd_arr = r["true_round_seq"].to_numpy(dtype=np.int32)
    lv_arr = r["shop_level"].to_numpy(dtype=np.int32)
    k_arr = r["k_slots"].to_numpy()
    cb_arr = r["is_clean_baseline_roll"].to_numpy(dtype=bool)
    zm_arr = r["is_zero_mira_strict_roll"].to_numpy(dtype=bool)
    spec_arr = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    mut_arr = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    frz_arr = r["frozen_carryover"].to_numpy(dtype=bool)
    frz_masks = [parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]

    # Group row indices by match_id
    by_match: dict[str, list[int]] = collections.defaultdict(list)
    for idx, v in enumerate(vids):
        by_match[str(v)].append(idx)

    # Accumulators:
    # 1) Primary MH: per tier T, per k in {1,2,3}, match_id -> (op_id, rbin) -> [y_k, e_k, y_0, e_0]
    #    Also k=2 vs k=1: match_id -> (op_id, rbin) -> [y_2, e_2, y_1, e_1]
    #    Also IMMEDIATE pair window (k=2 within <=1 round & <=15 clean rolls since buying 2nd copy!)
    # We first accumulate match -> (tier, op_id, rbin) -> dict[k_state, [y, e]]
    # and match -> (tier, shop_level) -> dict[k_state, [y, e]]
    # and Control A: match -> (tier, shop_level, op_id) -> dict[k_state, [y, e]] + per-op buy history!
    m_op_rbin: dict[str, dict[tuple[int, str, int], dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    )
    m_op_lv: dict[str, dict[tuple[int, str, int], dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    )
    m_lv_tier: dict[str, dict[tuple[int, int], dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    )
    # Control A: exact same (match_id, shop_level, op_id) — both causal AND excluding purchase rolls
    m_ctrl_a: dict[str, dict[tuple[int, int, str], dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    )
    m_ctrl_a_excl_buyroll: dict[str, dict[tuple[int, int, str], dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    )
    # Also store per-match raw counts for summary & pooled MH across tiers
    n_clean_rolls_used = 0
    n_tier_draws_used = collections.Counter()
    n_buys_in_solved_matches = collections.Counter()
    n_ops_reaching_k = collections.Counter()

    # For Control A Monte Carlo stopping-time calibration: record simple stats on bought ops in same (m, lv)
    # Specifically, for every (m, lv, op) that reached k>=2 within same (m, lv) (having rolls at k=0 before buy1 AND k=2 after buy2)
    ctrl_a_pair_records: list[dict[str, Any]] = []

    for mid, r_idxs in by_match.items():
        ban_info = solved_bans[mid]
        active_by_t: dict[int, list[str]] = ban_info["active_core_ops_by_tier"]
        active_set: set[str] = ban_info["active_core_ops_set"]
        buys = purchases_by_match.get(mid, [])
        # Sort buys chronologically
        buys_sorted = sorted(buys, key=lambda x: x[0])
        b_ptr = 0
        n_b = len(buys_sorted)

        k_bought: dict[str, int] = collections.Counter()
        buy2_round: dict[str, int] = {}
        buy2_roll_ord: dict[str, int] = {}
        buy_ts_list: dict[str, list[float]] = collections.defaultdict(list)
        clean_roll_ord = 0
        last_seen_trnd = 1

        # Track per-(lv, op) exposure/hits by k_state to build exact Control A
        lv_op_stats: dict[tuple[int, int, str], dict[int, list[float]]] = collections.defaultdict(
            lambda: collections.defaultdict(lambda: [0.0, 0.0])
        )
        lv_op_stats_excl: dict[tuple[int, int, str], dict[int, list[float]]] = collections.defaultdict(
            lambda: collections.defaultdict(lambda: [0.0, 0.0])
        )

        for r_pos, idx in enumerate(r_idxs):
            t_roll = float(ts_arr[idx])
            t_next_roll = float(ts_arr[r_idxs[r_pos + 1]]) if (r_pos + 1) < len(r_idxs) else float("inf")
            trnd = int(trnd_arr[idx])

            # Advance all self-purchases strictly BEFORE this roll's timestamp (100% causal!)
            while b_ptr < n_b and buys_sorted[b_ptr][0] < t_roll - 1e-4:
                b_ts, b_op, b_tier, b_conf_ov, b_cf = buys_sorted[b_ptr]
                b_ptr += 1
                if b_op in active_set:
                    k_bought[b_op] += 1
                    n_buys_in_solved_matches[b_tier] += 1
                    buy_ts_list[b_op].append(b_ts)
                    if k_bought[b_op] == 2:
                        buy2_round[b_op] = last_seen_trnd
                        buy2_roll_ord[b_op] = clean_roll_ord
            last_seen_trnd = trnd

            # Identify ops bought on THIS exact shop page (between t_roll and t_next_roll) for Control A2 buy-roll exclusion
            ops_bought_on_this_page: set[str] = set()
            j_b = b_ptr
            while j_b < n_b and buys_sorted[j_b][0] < t_next_roll - 1e-4:
                ops_bought_on_this_page.add(buys_sorted[j_b][1])
                j_b += 1

            # Clean roll gate
            base_ok = bool(zm_arr[idx]) if only_zero_mira_slots03 else bool(cb_arr[idx])
            if not base_ok or spec_arr[idx] or mut_arr[idx] or frz_arr[idx]:
                continue
            k_sl = int(k_arr[idx]) if pd.notna(k_arr[idx]) else 0
            max_s = min(4, k_sl) if only_zero_mira_slots03 else min(5, k_sl)
            fm = frz_masks[idx]

            # Count active-core-op draws by tier on this clean roll
            hits_by_t: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
            tot_by_t: dict[int, int] = collections.Counter()
            for s in range(max_s):
                if s < len(fm) and fm[s]:
                    continue
                oid = slot_ops[s][idx]
                cf = slot_cfs[s][idx]
                if isinstance(oid, str) and oid in active_set and pd.notna(cf) and float(cf) >= 0.80:
                    t_op = int(vis_ops[oid]["tier"])
                    hits_by_t[t_op][oid] += 1
                    tot_by_t[t_op] += 1

            if not tot_by_t:
                continue

            n_clean_rolls_used += 1
            clean_roll_ord += 1
            lv = int(lv_arr[idx])
            rb = round_bin(trnd)

            for t_op, d_t in tot_by_t.items():
                ops_t = active_by_t.get(t_op)
                if not ops_t:
                    continue
                M_t = len(ops_t)
                exp_each = float(d_t) / float(M_t)
                n_tier_draws_used[t_op] += d_t
                h_map = hits_by_t[t_op]

                # Fast path: only ops with k_bought > 0 or hit > 0 need individual dict writes?
                # No — every active op contributes to (op_id, rbin) k=0 baseline too!
                # M_t is ~8..16, and ~50k clean rolls * ~2 tiers * ~12 ops = ~1.2M tiny loop iterations (~1.5s in Python!)
                d_lv = m_lv_tier[mid][(t_op, lv)]
                for oid in ops_t:
                    kb = k_bought.get(oid, 0)
                    h_val = float(h_map.get(oid, 0))
                    k_key = "3+" if kb >= 3 else str(kb)

                    cell_or = m_op_rbin[mid][(t_op, oid, rb)]
                    cell_or[k_key][0] += h_val
                    cell_or[k_key][1] += exp_each

                    cell_ol = m_op_lv[mid][(t_op, oid, lv)]
                    cell_ol[k_key][0] += h_val
                    cell_ol[k_key][1] += exp_each

                    d_lv[k_key][0] += h_val
                    d_lv[k_key][1] += exp_each

                    # Immediate pair-hunting window: k==2 AND within <=1 round & <=15 clean rolls since buying 2nd copy
                    if kb == 2:
                        dr_since = trnd - buy2_round.get(oid, -999)
                        droll_since = clean_roll_ord - buy2_roll_ord.get(oid, -999)
                        if dr_since <= 1 and droll_since <= 15:
                            cell_or["2_imm"][0] += h_val
                            cell_or["2_imm"][1] += exp_each
                            cell_ol["2_imm"][0] += h_val
                            cell_ol["2_imm"][1] += exp_each
                            d_lv["2_imm"][0] += h_val
                            d_lv["2_imm"][1] += exp_each

                    # Record Control A per (t_op, lv, oid) for ops that will ever be bought in this match
                    lv_op_stats[(t_op, lv, oid)][min(kb, 3)][0] += h_val
                    lv_op_stats[(t_op, lv, oid)][min(kb, 3)][1] += exp_each
                    if oid not in ops_bought_on_this_page:
                        lv_op_stats_excl[(t_op, lv, oid)][min(kb, 3)][0] += h_val
                        lv_op_stats_excl[(t_op, lv, oid)][min(kb, 3)][1] += exp_each

        # Flush remaining buys after last clean roll just for summary count
        while b_ptr < n_b:
            b_ts, b_op, b_tier, _, _ = buys_sorted[b_ptr]
            b_ptr += 1
            if b_op in active_set:
                k_bought[b_op] += 1
                n_buys_in_solved_matches[b_tier] += 1

        for oid, cnt in k_bought.items():
            if cnt >= 1:
                n_ops_reaching_k["ge1"] += 1
            if cnt >= 2:
                n_ops_reaching_k["ge2"] += 1
            if cnt >= 3:
                n_ops_reaching_k["ge3"] += 1

        # Store Control A cells for ops that reached k>=1 in this match
        for (t_op, lv, oid), kdict in lv_op_stats.items():
            if k_bought.get(oid, 0) >= 1:
                ca_cell = m_ctrl_a[mid][(t_op, lv, oid)]
                for kv, (yv, ev) in kdict.items():
                    k_key = "3+" if kv >= 3 else str(kv)
                    ca_cell[k_key][0] += yv
                    ca_cell[k_key][1] += ev
        for (t_op, lv, oid), kdict in lv_op_stats_excl.items():
            if k_bought.get(oid, 0) >= 1:
                ca_cell = m_ctrl_a_excl_buyroll[mid][(t_op, lv, oid)]
                for kv, (yv, ev) in kdict.items():
                    k_key = "3+" if kv >= 3 else str(kv)
                    ca_cell[k_key][0] += yv
                    ca_cell[k_key][1] += ev

    # -----------------------------------------------------------------------
    # Compute All 4 Estimators per Tier (T1..T6) + Pooled Across All Tiers
    # -----------------------------------------------------------------------
    def build_mh_cells_from_table(
        table: dict[str, dict[Any, dict[str, list[float]]]],
        tier_filter: int | None,
        num_key: str,
        den_key: str,
    ) -> tuple[dict[str, dict[Any, tuple[float, float, float, float]]], float]:
        cells: dict[str, dict[Any, tuple[float, float, float, float]]] = {}
        exp_by_t = collections.Counter()
        for mid, od in table.items():
            mc: dict[Any, tuple[float, float, float, float]] = {}
            for skey, kd in od.items():
                t_op = skey[0]
                if tier_filter is not None and t_op != tier_filter:
                    continue
                yn, en = kd.get(num_key, [0.0, 0.0])
                yd, ed = kd.get(den_key, [0.0, 0.0])
                if en > 0 or ed > 0:
                    mc[skey] = (yn, en, yd, ed)
                    if en > 0:
                        exp_by_t[t_op] += en
            if mc:
                cells[mid] = mc

        def theo_for_t(t_op: int) -> float:
            cap = float(tier_caps[t_op])
            k_map = {"0": 0.0, "1": 1.0, "2": 2.0, "2_imm": 2.0, "3+": 3.25}
            kn = k_map[num_key]
            kd_v = k_map[den_key]
            return max(0.05, (cap - kn) / (cap - kd_v))

        if tier_filter is not None:
            theo = theo_for_t(tier_filter)
        else:
            tot_e = sum(exp_by_t.values())
            theo = sum(exp_by_t[t] * theo_for_t(t) for t in exp_by_t) / max(1e-9, tot_e)
        return cells, theo

    # 1A. Primary: Exact Same-Op x Same-Round-Bin Mantel-Haenszel (ZERO selection, ZERO Ban, ZERO stopping-time bias!)
    primary_same_op_rbin: dict[str, Any] = {}
    for comp_name, nk, dk in [
        ("k1_vs_k0", "1", "0"),
        ("k2_pair_vs_k0", "2", "0"),
        ("k2_immediate_pair_vs_k0", "2_imm", "0"),
        ("k2_pair_vs_k1", "2", "1"),
        ("k2_immediate_pair_vs_k1", "2_imm", "1"),
        ("k3plus_vs_k0", "3+", "0"),
    ]:
        comp_out: dict[str, Any] = {}
        cells_all, theo_all = build_mh_cells_from_table(m_op_rbin, None, nk, dk)
        comp_out["ALL_TIERS_POOLED"] = mh_ratio_cluster_boot(cells_all, theo_all, n_boot=1000, seed=20261211 + hash(comp_name) % 997)
        by_tier = {}
        for t in range(1, 7):
            cells_t, theo_t = build_mh_cells_from_table(m_op_rbin, t, nk, dk)
            by_tier[f"T{t}"] = mh_ratio_cluster_boot(cells_t, theo_t, n_boot=1000, seed=20261211 + t * 31 + hash(comp_name) % 997)
        comp_out["by_tier"] = by_tier
        primary_same_op_rbin[comp_name] = comp_out

    # 1B. Same-Op x Same-Shop-Level Mantel-Haenszel (exact same operator & shop level, ZERO stopping-time bias!)
    same_op_shop_lv_mh: dict[str, Any] = {}
    for comp_name, nk, dk in [
        ("k1_vs_k0", "1", "0"),
        ("k2_pair_vs_k0", "2", "0"),
        ("k2_immediate_pair_vs_k0", "2_imm", "0"),
        ("k2_pair_vs_k1", "2", "1"),
        ("k2_immediate_pair_vs_k1", "2_imm", "1"),
        ("k3plus_vs_k0", "3+", "0"),
    ]:
        cells_all, theo_all = build_mh_cells_from_table(m_op_lv, None, nk, dk)
        same_op_shop_lv_mh[comp_name] = mh_ratio_cluster_boot(cells_all, theo_all, n_boot=1000, seed=20261231 + hash(comp_name) % 997)

    # 2. Causal Tier x Shop-Level Active-Pool Mantel-Haenszel (ZERO future-peeking bias; compares bought vs unbought active ops at same tier & shop_level!)
    within_match_lv: dict[str, Any] = {}
    for comp_name, nk, dk in [
        ("k1_vs_k0", "1", "0"),
        ("k2_pair_vs_k0", "2", "0"),
        ("k2_immediate_pair_vs_k0", "2_imm", "0"),
        ("k2_pair_vs_k1", "2", "1"),
        ("k2_immediate_pair_vs_k1", "2_imm", "1"),
        ("k3plus_vs_k0", "3+", "0"),
    ]:
        comp_out = {}
        for t_key, t_flt in [("ALL_TIERS_POOLED", None)] + [(f"T{t}", t) for t in range(1, 7)]:
            cells_lv, theo_lv = build_mh_cells_from_table(m_lv_tier, t_flt, nk, dk)
            comp_out[t_key] = mh_ratio_cluster_boot(cells_lv, theo_lv, n_boot=1000, seed=20261251 + hash(comp_name + t_key) % 997)
        within_match_lv[comp_name] = comp_out

    # 3. Control A: Within-Operator Before-vs-After in the EXACT SAME Match & Shop Level
    #    - A1 (UNBIASED Causal Post-First-Buy Same-Match-Same-Level): among ALL (match, lv, op) that reached k>=1,
    #      compare k=2 vs k=1 (pooled across all k>=1 triples, ZERO future-peeking / stopping-time bias!).
    #    - A2 (Paired Same-Match-Same-Level-Same-Op EXCLUDING the purchase roll itself!):
    #      compares k=2 (after buy2) vs k=1 (between buy1 and buy2, excl buy2 roll) and vs k=0 (before buy1, excl buy1 roll),
    #      noting honestly that excluding buy rolls still leaves geometric waiting-time conditioning (players buy on sight -> pre-buy rate < p).
    control_a: dict[str, Any] = {}
    for comp_name, nk, dk, require_paired, use_excl_buyroll in [
        ("A1_causal_post_first_buy_k2_vs_k1_same_match_lv", "2", "1", False, False),
        ("A2_paired_excl_buyroll_same_match_lv_op_k2_vs_k1", "2", "1", True, True),
        ("A2_paired_excl_buyroll_same_match_lv_op_k2_vs_k0", "2", "0", True, True),
        ("A2_paired_excl_buyroll_same_match_lv_op_k1_vs_k0", "1", "0", True, True),
    ]:
        src_tbl = m_ctrl_a_excl_buyroll if use_excl_buyroll else m_ctrl_a
        comp_out = {}
        for t_key, t_flt in [("ALL_TIERS_POOLED", None)] + [(f"T{t}", t) for t in range(1, 7)]:
            pm = {}
            exp_t = collections.Counter()
            n_triples = 0
            for mid, cad in src_tbl.items():
                yn = en = yd = ed = 0.0
                for (t_op, lv, oid), kd in cad.items():
                    if t_flt is not None and t_op != t_flt:
                        continue
                    a_y, a_e = kd.get(nk, [0.0, 0.0])
                    b_y, b_e = kd.get(dk, [0.0, 0.0])
                    if require_paired:
                        if a_e > 0 and b_e > 0:
                            yn += a_y; en += a_e; yd += b_y; ed += b_e
                            exp_t[t_op] += a_e
                            n_triples += 1
                    else:
                        if a_e > 0 or b_e > 0:
                            yn += a_y; en += a_e; yd += b_y; ed += b_e
                            if a_e > 0:
                                exp_t[t_op] += a_e
                            n_triples += 1
                if en > 0 or ed > 0:
                    pm[mid] = (yn, en, yd, ed)
            k_map = {"0": 0.0, "1": 1.0, "2": 2.0, "3+": 3.25}
            if t_flt is not None:
                cap = float(tier_caps[t_flt])
                theo = max(0.05, (cap - k_map[nk]) / (cap - k_map[dk]))
            else:
                tot_e = sum(exp_t.values())
                theo = sum(exp_t[t] * max(0.05, (tier_caps[t] - k_map[nk]) / (tier_caps[t] - k_map[dk])) for t in exp_t) / max(1e-9, tot_e)
            res = simple_ratio_cluster_boot(pm, theo, n_boot=1000, seed=20261281 + hash(comp_name + t_key) % 997)
            res["n_match_lv_op_triples"] = n_triples
            comp_out[t_key] = res
        control_a[comp_name] = comp_out

    return {
        "era": era_name,
        "filter_mode": "zero_mira_slots_0_to_3" if only_zero_mira_slots03 else "clean_baseline_all_slots",
        "n_solved_ban_matches": len(by_match),
        "n_clean_rolls_used": n_clean_rolls_used,
        "n_active_core_draws_by_tier": {f"T{t}": int(n_tier_draws_used[t]) for t in range(1, 7)},
        "n_detected_buys_in_solved_matches_by_tier": {f"T{t}": int(n_buys_in_solved_matches[t]) for t in range(1, 7)},
        "n_match_op_instances_reaching_k": dict(n_ops_reaching_k),
        "primary_same_op_same_round_mh": primary_same_op_rbin,
        "same_op_same_shop_level_mh": same_op_shop_lv_mh,
        "causal_tier_shop_level_active_pool_mh": within_match_lv,
        "control_a_within_match_lv_op": control_a,
    }


def main() -> None:
    t0 = time.time()
    print("[1/4] Loading dual-era gamedata & dataset_mega_v3...")
    gd = build_dual_era_gamedata(DATA_V311, DATA_V31)
    rolls = pd.read_parquet(DS_DIR / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(DS_DIR / "card_draws_clean.parquet")

    rolls, draws = canonicalize_dual_era_tables(rolls, draws, gd)
    rolls, draws, vid_time_bounds, n_split = split_multimatch_vods(rolls, draws)
    rolls = assign_true_round_seq(rolls)
    solved_bans = solve_exact_match_bans(draws, gd)

    # Map original video_id -> patch_era
    orig_era = rolls.groupby("orig_video_id")["patch_era"].first().to_dict()
    orig_vids = sorted(vid_time_bounds.keys())
    vis_op_tiers = {cid: int(op["tier"]) for cid, op in gd["visible_ops"].items()}

    print(
        f"  Loaded {len(rolls):,} rolls across {len(orig_vids)} VODs -> {rolls['video_id'].nunique()} split matches "
        f"({n_split} multi-match VODs split), exact-5-core-Ban solved: {len(solved_bans)} matches. ({time.time()-t0:.1f}s)"
    )

    print(f"[2/4] Extracting high-confidence self-purchases from {len(orig_vids)} snapshots.jsonl via {os.cpu_count()} cores...")
    t1 = time.time()
    tasks = [
        (vid, str(orig_era.get(vid, "v3_1_1_post1202")), vid_time_bounds[vid], gd["uniq_name_to_id"], gd["v31_to_canon"], vis_op_tiers)
        for vid in orig_vids
    ]

    qc_tot = collections.Counter()
    purchases_by_match: dict[str, list[tuple[float, str, int, int, float]]] = collections.defaultdict(list)
    buys_by_tier = collections.Counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        for res in ex.map(_extract_purchases_worker, tasks, chunksize=16):
            for k, v in res["qc"].items():
                qc_tot[k] += v
            for m_id, ts_buy, cid, tier_val, had_ov, cf in res["purchases"]:
                purchases_by_match[m_id].append((ts_buy, cid, tier_val, had_ov, cf))
                buys_by_tier[tier_val] += 1

    print(
        f"  Extracted {qc_tot['char_buys_accepted']:,} high-confidence built-in operator purchases "
        f"(rejected {qc_tot['buy_only_rejected_changed_occ']} changed-occ, {qc_tot['buy_only_rejected_all_blank']} all-blank, "
        f"{qc_tot['blink_back_rejected']} blink-backs) in {time.time()-t1:.1f}s!"
    )
    print("  Buys by tier:", {f"T{t}": buys_by_tier[t] for t in range(1, 7)})
    print(
        f"  Funds QC: non-null snaps={qc_tot['funds_non_null_snaps']}/{qc_tot['n_snaps']} "
        f"({qc_tot['funds_non_null_snaps']/max(1,qc_tot['n_snaps'])*100:.1f}%); "
        f"among buys w/ both funds: dec={qc_tot['char_buys_funds_decreased']}, "
        f"zero={qc_tot['char_buys_funds_zero_delta']}, inc={qc_tot['char_buys_funds_increased']}"
    )

    print("[3/4] Running ALL & POST_1202 statistical tests (primary + zero-mira-0..3 sensitivity)...")
    t2 = time.time()
    res_all = run_era_analysis("ALL", rolls, solved_bans, purchases_by_match, gd, only_zero_mira_slots03=False)
    res_post = run_era_analysis("POST_1202", rolls, solved_bans, purchases_by_match, gd, only_zero_mira_slots03=False)
    res_all_zm03 = run_era_analysis("ALL", rolls, solved_bans, purchases_by_match, gd, only_zero_mira_slots03=True)
    print(f"  Analysis complete in {time.time()-t2:.1f}s!")

    out = {
        "meta": {
            "question": "手上凑对子（已经买走 1 张 / 2 张同名干员）之后，商店会不会暗中压低第 2 张 / 第 3 张的刷出率，卡你合金？",
            "canonical_spec": "378fb93 dual-era (act3autochess-v3_1_1 + act3autochess-v3_1), split_multimatch_vods, assign_true_round_seq, exact 5-core Ban active_core_ops",
            "n_vods_in_rolls_raw_clean": len(orig_vids),
            "n_split_matches_total": int(rolls["video_id"].nunique()),
            "n_multimatch_vods_split": int(n_split),
            "n_exact_5core_ban_matches_all": len(solved_bans),
            "n_exact_5core_ban_matches_post1202": int(sum(1 for v in solved_bans.values() if v["patch_era"] == "v3_1_1_post1202")),
            "official_4p_tier_caps": {f"T{k}": int(v) for k, v in sorted(gd["tier_copies_4p"].items())},
            "official_copyweighted_expected_ratios_vs_k0": {
                f"T{t}": {
                    "cap": int(cap),
                    "k1_vs_k0": round((cap - 1) / cap, 4),
                    "k2_vs_k0": round((cap - 2) / cap, 4),
                    "k3_vs_k0": round((cap - 3) / cap, 4),
                    "k2_vs_k1": round((cap - 2) / (cap - 1), 4),
                }
                for t, cap in sorted(gd["tier_copies_4p"].items())
            },
            "runtime_sec": round(time.time() - t0, 2),
        },
        "purchase_extraction_qc": {
            **dict(qc_tot),
            "char_buys_by_tier": {f"T{t}": int(buys_by_tier[t]) for t in range(1, 7)},
            "sell_back_observability_note": (
                "Shop snapshots (`*.snapshots.jsonl`) capture the shop bar and HUD (`funds` is non-null on "
                f"{qc_tot['funds_non_null_snaps']/max(1,qc_tot['n_snaps'])*100:.1f}% of snapshots), NOT the player's board/bench. "
                "Therefore, operator sell-backs (which return copies to the shared pool) and uncaptured fast buys/triple-merge reward picks "
                "cannot be directly observed from snapshots alone. We additionally evaluate a short post-buy window "
                "(`k2_immediate_pair`: rolls within <=1 round and <=15 clean refreshes after buying the 2nd copy), "
                "which reduces sell-back opportunity, though unobserved bench sell-backs remain a potential confounder."
            ),
            "stopping_time_methodology_note": (
                "Comparing k=2 against k=0 strictly BEFORE the 1st buy inside the same (match, shop_level, op) triple "
                "(literal Control A2) suffers from geometric stopping-time downward bias on k=0 (if a player buys an op on sight, "
                "rolls strictly before the 1st buy are conditioned on NOT having bought it yet, artificially depressing k=0 rate). "
                "Our PRIMARY estimator (`primary_same_op_same_round_mh`) and Control A1 (`k=2 vs k=1` across ops that reached k>=1) "
                "define cumulative purchase exposure prospectively from pre-roll purchases only (zero future peeking), avoiding mechanical "
                "stopping-time lookahead and controlling for Ban-pool membership and (op, shop_level, round_bucket) strata; however, "
                "unobserved bench sell-backs, concurrent teammate buys/sells, and endogenous post-buy rolling decisions remain potential confounders."
            ),
        },
        "ALL": res_all,
        "POST_1202": res_post,
        "SENSITIVITY_ALL_ZERO_MIRA_SLOTS_0_TO_3": res_all_zm03,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    # Print crisp terminal summary
    for label, block in [("ALL", res_all), ("POST_1202", res_post), ("ALL_ZM_SLOTS03", res_all_zm03)]:
        print(f"\n================ {label} (m={block['n_solved_ban_matches']}, rolls={block['n_clean_rolls_used']:,}) ================")
        prim = block["primary_same_op_same_round_mh"]
        for cname in ["k1_vs_k0", "k2_pair_vs_k0", "k2_immediate_pair_vs_k0", "k2_pair_vs_k1", "k2_immediate_pair_vs_k1", "k3plus_vs_k0"]:
            st = prim[cname]["ALL_TIERS_POOLED"]
            if "mh_ratio" in st:
                print(
                    f"  [Primary MH {cname:23s}] obs={st['mh_ratio']:.4f} 95%CI=[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] "
                    f"vs theo={st['theo_copyweighted_ratio']:.4f} (p_vs_theo={st['p_vs_theo']:.4f}, p_vs_1={st['p_vs_1']:.4f}, "
                    f"hits={st['hits_num']}/{st['hits_den']})"
                )
        print("  Per-tier k2_pair_vs_k0 (Primary MH):")
        for t in range(1, 7):
            st = prim["k2_pair_vs_k0"]["by_tier"][f"T{t}"]
            if "mh_ratio" in st:
                print(
                    f"    T{t} (cap={gd['tier_copies_4p'][t]:2d}): obs={st['mh_ratio']:.4f} 95%CI=[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] "
                    f"vs theo={st['theo_copyweighted_ratio']:.4f} (p_theo={st['p_vs_theo']:.4f}, hits_k2={st['hits_num']})"
                )
        print("  Same-Op x Same-Shop-Level MH (ALL_TIERS_POOLED):")
        for cname, st in block["same_op_same_shop_level_mh"].items():
            if "mh_ratio" in st:
                print(
                    f"    [Op x Lv MH {cname:23s}] obs={st['mh_ratio']:.4f} 95%CI=[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] "
                    f"vs theo={st['theo_copyweighted_ratio']:.4f} (p_theo={st['p_vs_theo']:.4f})"
                )
        print("  Causal Tier x Shop-Level Active-Pool MH (ALL_TIERS_POOLED):")
        for cname, cdict in block["causal_tier_shop_level_active_pool_mh"].items():
            st = cdict["ALL_TIERS_POOLED"]
            if "mh_ratio" in st:
                print(
                    f"    [Tier x Lv {cname:23s}] obs={st['mh_ratio']:.4f} 95%CI=[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] "
                    f"vs theo={st['theo_copyweighted_ratio']:.4f} (p_theo={st['p_vs_theo']:.4f})"
                )
        print("  Control A (Same Match & Shop Level & Operator):")
        for cname, cdict in block["control_a_within_match_lv_op"].items():
            st = cdict["ALL_TIERS_POOLED"]
            if "ratio" in st:
                print(
                    f"    {cname:55s}: obs={st['ratio']:.4f} 95%CI=[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] "
                    f"vs theo={st['theo_copyweighted_ratio']:.4f} (p_theo={st['p_vs_theo']:.4f}, hits={st['hits_num']}/{st['hits_den']})"
                )


if __name__ == "__main__":
    main()
'''


def main() -> None:
    print("Uploading .\\_pair_hold_check.py to remote_worker...")
    p_up = subprocess.run(
        ["ssh", "remote_worker", r'.\.venv\Scripts\python.exe -c "import sys; open(r\".\_pair_hold_check.py\",\"wb\").write(sys.stdin.buffer.read())"'],
        input=REMOTE_SCRIPT.encode("utf-8"),
        capture_output=True,
    )
    if p_up.returncode != 0:
        print("Upload failed:", p_up.stderr.decode("utf-8", "replace"))
        sys.exit(1)

    print("Running _pair_hold_check.py on remote_worker...")
    p_run = subprocess.run(
        ["ssh", "remote_worker", r'.\.venv\Scripts\python.exe .\_pair_hold_check.py'],
        capture_output=True,
    )
    print(p_run.stdout.decode("utf-8", "replace"))
    if p_run.returncode != 0:
        print("Remote run failed:", p_run.stderr.decode("utf-8", "replace"))
        sys.exit(1)

    print(f"Downloading JSON -> {OUT_JSON} ...")
    p_dl = subprocess.run(
        ["ssh", "remote_worker", r'.\.venv\Scripts\python.exe -c "import sys; sys.stdout.buffer.write(open(r\".\_pair_hold_purchase_test.json\",\"rb\").read())"'],
        capture_output=True,
    )
    if p_dl.returncode != 0:
        print("Download failed:", p_dl.stderr.decode("utf-8", "replace"))
        sys.exit(1)
    data = json.loads(p_dl.stdout.decode("utf-8"))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)!")


if __name__ == "__main__":
    main()
