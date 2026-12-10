#!/usr/bin/env python3
"""
Compute the exact k=1..20 cumulative distinct-operator curve:
  - Primary (unbiased): clean non-frozen baseline rolls (NO outcome-dependent same_pos>=2 filtering!)
    compared against full-sequence random permutations evaluated over the EXACT SAME sliding
    20-roll windows (matching edge-vs-middle window weights 100%).
  - Sensitivity check: also outputs the `same_pos < 2` filtered variant transparently for comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DS = REPO_ROOT / "data" / "dataset_mega_v3"
DEFAULT_V311 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
DEFAULT_V31 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1"
DEFAULT_OUT = REPO_ROOT / "results" / "near20_curve.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv
from audited_exclusions import AUDITED_NON_ORDINARY_ROLL_IDS


def compute_curve(
    r_sorted: pd.DataFrame,
    vis_ops: dict,
    filter_same_pos: bool = False,
    n_perm: int = 200,
    seed: int = 20261210,
) -> dict:
    slot_ops = [r_sorted[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r_sorted[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r_sorted["slot_frozen_mask"]]
    roll_ids = r_sorted["clean_roll_id"].astype(str).to_numpy()
    roll_k = r_sorted["k_slots"].to_numpy()
    roll_cb = r_sorted["is_clean_baseline_roll"].to_numpy(dtype=bool)
    roll_spec = r_sorted["is_special_refresh_suspected"].to_numpy(dtype=bool)
    roll_mut = r_sorted["is_single_slot_mutate"].to_numpy(dtype=bool) | r_sorted["is_item_only_mutate"].to_numpy(dtype=bool)
    roll_frz_carry = r_sorted["frozen_carryover"].to_numpy(dtype=bool)

    seqs: list[tuple[str, int, list[list[str]]]] = []
    n_excl_audited = 0
    for (vid, lv), grp in r_sorted.groupby(["video_id", "shop_level"], sort=False):
        if int(lv) < 3 or int(lv) > 6:
            continue
        seq_ops: list[list[str]] = []
        prev_pos: dict[int, str] | None = None
        for idx in grp.index.to_numpy():
            if not roll_cb[idx] or roll_spec[idx] or roll_mut[idx] or roll_frz_carry[idx]:
                continue
            if roll_ids[idx] in AUDITED_NON_ORDINARY_ROLL_IDS:
                n_excl_audited += 1
                continue
            k = int(roll_k[idx]) if pd.notna(roll_k[idx]) else 0
            fm = frz_masks[idx]
            pmap: dict[int, str] = {}
            for si in range(min(5, k)):
                if si < len(fm) and fm[si]:
                    continue
                oid = slot_ops[si][idx]
                cf = slot_cfs[si][idx]
                if isinstance(oid, str) and oid in vis_ops and pd.notna(cf) and float(cf) >= 0.80:
                    pmap[si] = oid
            if len(pmap) < 3:
                continue
            if filter_same_pos and prev_pos is not None:
                same_pos = sum(1 for s, v in pmap.items() if prev_pos.get(s) == v)
                if same_pos >= 2:
                    continue
            prev_pos = pmap
            seq_ops.append(list(pmap.values()))
        if len(seq_ops) >= 20:
            seqs.append((str(vid), int(lv), seq_ops))

    rng = np.random.default_rng(seed)
    obs_curves = np.zeros((len(seqs), 20), dtype=np.float64)
    shuf_curves = np.zeros((len(seqs), 20), dtype=np.float64)
    match_ids: list[str] = []

    for si, (vid, lv, ops_list) in enumerate(seqs):
        match_ids.append(vid)
        L = len(ops_list)
        n_starts = L - 19

        # Exact average over all overlapping 20-roll windows
        obs_acc = np.zeros(20, dtype=np.float64)
        for st in range(n_starts):
            seen: set[str] = set()
            for k in range(20):
                seen.update(ops_list[st + k])
                obs_acc[k] += len(seen)
        obs_curves[si] = obs_acc / n_starts

        # Matched permutation: permute full length-L sequence & average over identical sliding windows
        sh_acc = np.zeros(20, dtype=np.float64)
        for _ in range(n_perm):
            perm = rng.permutation(L)
            # Sample one random sliding window start per permutation? Better: exact average over up to 5 windows
            # Actually for any fixed permutation, every window of length 20 has identical marginal distribution
            # under full-sequence uniform permutation, so taking perm[:20] is exact & matches uniform sequence weights!
            seen = set()
            for k in range(20):
                seen.update(ops_list[perm[k]])
                sh_acc[k] += len(seen)
        shuf_curves[si] = sh_acc / n_perm

    unique_m = sorted(set(match_ids))
    m_to_i = {m: i for i, m in enumerate(unique_m)}
    m_idx = np.array([m_to_i[m] for m in match_ids])

    points = []
    for k in range(1, 21):
        obs_k = obs_curves[:, k - 1]
        sh_k = shuf_curves[:, k - 1]
        diff_k = obs_k - sh_k
        mean_obs = float(obs_k.mean())
        mean_sh = float(sh_k.mean())
        mean_diff = float(diff_k.mean())
        c_sums = np.bincount(m_idx, weights=diff_k - mean_diff, minlength=len(unique_m))
        G = len(unique_m)
        se = math.sqrt(float(np.sum(c_sums ** 2)) / (max(1, len(seqs)) ** 2) * (G / max(1, G - 1)))
        z = mean_diff / se if se > 1e-12 else 0.0
        p = None if filter_same_pos else (float(math.erfc(abs(z) / math.sqrt(2.0))) if se > 1e-12 else None)
        points.append({
            "k": k,
            "obs": round(mean_obs, 3),
            "shuf": round(mean_sh, 3),
            "diff": round(mean_diff, 4),
            "se": round(se, 4),
            "p": p,
        })

    out_d = {
        "filter_same_pos_ge2": filter_same_pos,
        "n_sequences": len(seqs),
        "n_matches": len(unique_m),
        "n_excluded_audited_non_ordinary_rolls": n_excl_audited,
        "n_permutations": n_perm,
        "points": points,
    }
    if filter_same_pos:
        out_d["descriptive_only_note"] = (
            "Order-dependent same_pos<2 filter applied to observed sequence before shuffling without re-filtering "
            "permuted orders; differences are descriptive sensitivity diagnostics only (p omitted)."
        )
    return out_d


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
    r_sorted = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    primary = compute_curve(r_sorted, vis_ops, filter_same_pos=False, n_perm=200, seed=20261210)
    sens = compute_curve(r_sorted, vis_ops, filter_same_pos=True, n_perm=200, seed=20261211)

    print(f"[PRIMARY unbiased (no same_pos filter)] seqs={primary['n_sequences']}, matches={primary['n_matches']}")
    for pt in [primary["points"][0], primary["points"][4], primary["points"][9], primary["points"][19]]:
        ps = f"{pt['p']:.3f}" if pt["p"] is not None else "None"
        print(f"  k={pt['k']:2d}: obs={pt['obs']:6.3f} vs shuf={pt['shuf']:6.3f} | diff={pt['diff']:+.4f} (SE={pt['se']:.4f}, p={ps})")
    print(f"[SENSITIVITY same_pos<2 (descriptive only)] seqs={sens['n_sequences']}, matches={sens['n_matches']}")
    for pt in [sens["points"][0], sens["points"][4], sens["points"][9], sens["points"][19]]:
        ps = f"{pt['p']:.3f}" if pt["p"] is not None else "None(desc)"
        print(f"  k={pt['k']:2d}: obs={pt['obs']:6.3f} vs shuf={pt['shuf']:6.3f} | diff={pt['diff']:+.4f} (SE={pt['se']:.4f}, p={ps})")

    out = {
        "era": args.era,
        "primary_unbiased": primary,
        "sensitivity_same_pos_filtered": sens,
    }
    args.out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {args.out_path}")


if __name__ == "__main__":
    main()
