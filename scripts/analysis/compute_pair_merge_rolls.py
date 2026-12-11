#!/usr/bin/env python3
"""
Exact Official act3autochess-v3_1_1 (mode_multi_abyss, 4P Multiplayer) Pair-Merge Refresh Calculator.

Computes exact expected refreshes E[Y] (and median / P90 refreshes) to merge at least 1 pair
("新碰出来一对", hitting the 3rd copy of ANY of your X held distinct pairs of tier t)
at shop level n in {3, 4, 5, 6}, under official copyWeighted without-replacement-per-page shop rules:
  - 4P multiplayer poolCopies (coopPoolMultiplier = 2): T1=24, T2=28, T3=36, T4=32, T5=16, T6=10
  - mode_multi_abyss shopSlots: L3=4, L4=5, L5=5, L6=5
  - 5 core + 5 addon random bans sampled from official act3autochess-v3_1_1/chess.json + bonds.json
  - Exact within-page hypergeometric miss probability:
        q = C(N_rem - M, S_n) / C(N_rem, S_n),  where N_rem = N_n - 2X,  M = X * (c(t) - 2)
        p = 1 - q,  E[Y | Ban] = 1 / p
  - Also evaluates 1P solo pool (coopPoolMultiplier = 1) and mid-game teammate-thinning sensitivity.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "pair_merge_expected_rolls_v311.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv  # noqa: E402


def exact_hit_prob(N_rem: int, M: int, slots: int) -> float:
    if M <= 0 or N_rem < slots:
        return 0.0
    if M > N_rem - slots:
        return 1.0
    q = 1.0
    for j in range(slots):
        q *= (N_rem - M - j) / (N_rem - j)
    return 1.0 - q


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute exact v3.1.1 pair-merge expected refreshes across L3..L6.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()
    data_dir = args.data_dir
    out_json = args.out_path

    cfg = json.load(open(data_dir / "config.json", encoding="utf-8"))
    econ = cfg["economy"]
    mult_4p = int(econ["coopPoolMultiplier"])  # 2
    copies_1p = {int(k): int(v) for k, v in econ["poolCopies"].items()}
    copies_4p = {t: c * mult_4p for t, c in copies_1p.items()}
    abyss_slots = {int(k): int(v["chess"]) for k, v in cfg["modes"]["mode_multi_abyss"]["shopSlots"].items()}

    gd = htv.load_v311_gamedata(data_dir)
    core_bonds = list(gd["core_bonds"])
    addon_bonds = list(gd["addon_bonds"])
    vis_ops = [
        (cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"]))
        for cid, op in gd["visible_ops"].items()
    ]

    # Sample 5,000 exact 5+5 random bans
    N_BANS = 5000
    rng = np.random.default_rng(20261211)
    tier_counts = np.zeros((N_BANS, 7), dtype=np.int32)  # index 1..6
    for b in range(N_BANS):
        off_core = set(rng.choice(core_bonds, size=5, replace=False))
        off_addon = set(rng.choice(addon_bonds, size=5, replace=False))
        for _, tr, oc, oa in vis_ops:
            if oc:
                active = not oc.issubset(off_core)
            else:
                active = (not oa.issubset(off_addon)) if oa else True
            if active:
                tier_counts[b, tr] += 1

    print("=== Official v3.1.1 Active Ops per Tier (5,000 random 5+5 Bans) ===")
    total_vis_by_t = {t: sum(1 for _, tr, _, _ in vis_ops if tr == t) for t in range(1, 7)}
    tier_stats = {}
    for t in range(1, 7):
        arr = tier_counts[:, t]
        tier_stats[t] = {
            "catalog_ops": total_vis_by_t[t],
            "mean_active_ops": round(float(arr.mean()), 2),
            "min_active_ops": int(arr.min()),
            "p05_active_ops": int(np.percentile(arr, 5)),
            "max_active_ops": int(arr.max()),
            "copies_4p": copies_4p[t],
            "rem_per_pair_4p": copies_4p[t] - 2,
            "copies_1p": copies_1p[t],
            "rem_per_pair_1p": copies_1p[t] - 2,
        }
        print(
            f"  T{t}: catalog={total_vis_by_t[t]:2d}, active mean={arr.mean():5.2f} "
            f"[min={arr.min():2d}, p05={int(np.percentile(arr,5)):2d}, max={arr.max():2d}] | "
            f"4P cap={copies_4p[t]:2d} (rem/pair={copies_4p[t]-2:2d})"
        )

    # Precompute cumulative active pool copies N_n(b) for n=3..6
    pool_4p = {}
    pool_1p = {}
    for n in range(3, 7):
        tot4 = np.zeros(N_BANS, dtype=np.int32)
        tot1 = np.zeros(N_BANS, dtype=np.int32)
        for t in range(1, n + 1):
            tot4 += tier_counts[:, t] * copies_4p[t]
            tot1 += tier_counts[:, t] * copies_1p[t]
        pool_4p[n] = tot4
        pool_1p[n] = tot1
        print(
            f"  L{n} (slots={abyss_slots[n]}): 4P pool mean={tot4.mean():7.1f} "
            f"[P10={np.percentile(tot4,10):.0f}, P90={np.percentile(tot4,90):.0f}] | "
            f"1P pool mean={tot1.mean():6.1f}"
        )

    results = {
        "meta": {
            "game_spec": "act3autochess-v3_1_1",
            "mode": "mode_multi_abyss (终极多人, coopPoolMultiplier=2)",
            "n_ban_samples": N_BANS,
            "shop_slots": {str(n): abyss_slots[n] for n in range(3, 7)},
            "pool_copies_4p": {str(t): copies_4p[t] for t in range(1, 7)},
            "pool_copies_1p": {str(t): copies_1p[t] for t in range(1, 7)},
            "rem_per_pair_4p": {str(t): copies_4p[t] - 2 for t in range(1, 7)},
            "tier_active_stats": {str(t): tier_stats[t] for t in range(1, 7)},
            "x_range": list(range(1, 9)),
            "note": (
                "Exact within-page hypergeometric without-replacement model under copyWeighted rules. "
                "E[Y] = E_ban[1 / p_hit], where p_hit = 1 - C(N_n - 2X - X*(c(t)-2), S_n) / C(N_n - 2X, S_n). "
                "Assumes X distinct non-golden pairs of tier t held by player (2X copies removed from full Ban-active pool), "
                "no additional copies removed by teammates (baseline), and counts refreshes until hitting the 3rd copy of ANY of the X pairs."
            ),
        },
        "levels": {},
    }

    for n in range(3, 7):
        S_n = abyss_slots[n]
        tot4 = pool_4p[n]
        tot1 = pool_1p[n]
        lv_obj = {
            "shop_level": n,
            "slots": S_n,
            "mean_pool_4p": round(float(tot4.mean()), 1),
            "p10_pool_4p": round(float(np.percentile(tot4, 10)), 1),
            "p90_pool_4p": round(float(np.percentile(tot4, 90)), 1),
            "tiers": {},
        }
        print(f"\n================ {n} 本 (商店 {S_n} 槽, 4P 均池 {tot4.mean():.1f} 张) ================")
        header = "Tier(rem) | " + " | ".join(f"X={x:d}" for x in range(1, 9))
        print(header)
        print("-" * len(header))
        for t in range(1, n + 1):
            c4 = copies_4p[t]
            rem4 = c4 - 2
            c1 = copies_1p[t]
            rem1 = c1 - 2
            pts = []
            row_str = []
            for x in range(1, 9):
                valid_mask = tier_counts[:, t] >= x
                valid_frac = float(valid_mask.mean())
                if valid_mask.sum() == 0:
                    row_str.append("  N/A ")
                    continue
                ey_list = []
                p_list = []
                ey1_list = []
                ey_thin60_list = []
                for b in np.nonzero(valid_mask)[0]:
                    N_rem = int(tot4[b]) - 2 * x
                    M = x * rem4
                    p = exact_hit_prob(N_rem, M, S_n)
                    p_list.append(p)
                    ey_list.append(1.0 / p)
                    # Sensitivity: teammates + player hold 60 other cards (typical mid-late thinning)
                    N_thin = max(S_n + M, N_rem - 60)
                    p_thin = exact_hit_prob(N_thin, M, S_n)
                    ey_thin60_list.append(1.0 / p_thin)
                    # 1P solo comparison
                    p1 = exact_hit_prob(int(tot1[b]) - 2 * x, x * rem1, S_n)
                    ey1_list.append(1.0 / p1)

                ey_arr = np.array(ey_list)
                p_arr = np.array(p_list)
                # Geometric median (50% hit) and P90 (90% hit) using mean hit prob
                p_mean = float(p_arr.mean())
                med_y = math.ceil(math.log(0.5) / math.log(1.0 - p_mean)) if p_mean < 1.0 else 1
                p90_y = math.ceil(math.log(0.1) / math.log(1.0 - p_mean)) if p_mean < 1.0 else 1
                ey_mean = float(ey_arr.mean())
                pts.append({
                    "x": x,
                    "valid_ban_pct": round(valid_frac * 100.0, 1),
                    "p_hit_per_roll_pct": round(p_mean * 100.0, 2),
                    "mean_rolls": round(ey_mean, 2),
                    "ban_p10_rolls": round(float(np.percentile(ey_arr, 10)), 2),
                    "ban_p90_rolls": round(float(np.percentile(ey_arr, 90)), 2),
                    "median_rolls": med_y,
                    "p90_rolls": p90_y,
                    "mean_rolls_thin60": round(float(np.mean(ey_thin60_list)), 2),
                    "mean_rolls_1p": round(float(np.mean(ey1_list)), 2),
                })
                row_str.append(f"{ey_mean:5.2f}D")
            lv_obj["tiers"][f"T{t}"] = {
                "tier": t,
                "copies_4p": c4,
                "rem_per_pair_4p": rem4,
                "points": pts,
            }
            print(f"T{t} (剩{rem4:2d}) | " + " | ".join(row_str))
        results["levels"][f"L{n}"] = lv_obj

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved exact results to {out_json}")


if __name__ == "__main__":
    main()
