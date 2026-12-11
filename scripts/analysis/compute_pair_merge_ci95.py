#!/usr/bin/env python3
"""
Compute exact 1~4-tier mean expected refreshes AND exact 95% predictive intervals across L3..L6
(act3autochess-v3_1_1, mode_multi_abyss 4P x2, 5,000 random 5+5 Bans):
  1) Single-attempt exact mixture distribution Y (marginalized over 5,000 Bans x equal-weight tiers):
       F(k) = P(Y <= k) = 1 - E_{ban, t}[ (1 - p_{ban, t})^k ]
     Gives exact:
       - Mean E[Y]
       - 95% predictive interval [P2.5, P97.5] (actual refreshes in 95% of attempts)
       - Median P50, P90, P95
  2) Ban-seed 95% interval of the expected mean E[Y | Ban]: [Ban_P2.5, Ban_P97.5]
Outputs -> results/pair_merge_t1_t4_mean_ci95_v311.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "pair_merge_t1_t4_mean_ci95_v311.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_tests_video as htv  # noqa: E402


def exact_hit_prob_vec(N_rem: np.ndarray, M: int, slots: int) -> np.ndarray:
    q = np.ones_like(N_rem, dtype=np.float64)
    for j in range(slots):
        q *= (N_rem - M - j) / (N_rem - j)
    return 1.0 - q


def exact_quantile_from_p(p_mat: np.ndarray, q_level: float, max_k: int = 400) -> int:
    """Exact smallest integer k >= 1 such that E[1 - (1 - p)^k] >= q_level."""
    q_mat = 1.0 - p_mat.ravel()
    # Use log for speed & stability
    log_q = np.log(np.clip(q_mat, 1e-15, 1.0))
    for k in range(1, max_k + 1):
        cdf = 1.0 - float(np.mean(np.exp(k * log_q)))
        if cdf >= q_level:
            return k
    return max_k


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute exact v3.1.1 1~4-tier pair-merge means and 95% predictive intervals.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()
    data_dir = args.data_dir
    dst = args.out_path

    cfg = json.load(open(data_dir / "config.json", encoding="utf-8"))
    econ = cfg["economy"]
    mult_4p = int(econ["coopPoolMultiplier"])
    copies_4p = {int(k): int(v) * mult_4p for k, v in econ["poolCopies"].items()}
    abyss_slots = {int(k): int(v["chess"]) for k, v in cfg["modes"]["mode_multi_abyss"]["shopSlots"].items()}

    gd = htv.load_v311_gamedata(data_dir)
    core_bonds = list(gd["core_bonds"])
    addon_bonds = list(gd["addon_bonds"])
    vis_ops = [
        (cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"]))
        for cid, op in gd["visible_ops"].items()
    ]

    N_BANS = 5000
    rng = np.random.default_rng(20261211)
    tier_counts = np.zeros((N_BANS, 7), dtype=np.int32)
    for b in range(N_BANS):
        off_core = set(rng.choice(core_bonds, size=5, replace=False))
        off_addon = set(rng.choice(addon_bonds, size=5, replace=False))
        for _, tr, oc, oa in vis_ops:
            active = (not oc.issubset(off_core)) if oc else ((not oa.issubset(off_addon)) if oa else True)
            if active:
                tier_counts[b, tr] += 1

    pool_4p = {}
    for n in range(3, 7):
        tot4 = np.zeros(N_BANS, dtype=np.int32)
        for t in range(1, n + 1):
            tot4 += tier_counts[:, t] * copies_4p[t]
        pool_4p[n] = tot4

    out = {
        "meta": {
            "game_spec": "act3autochess-v3_1_1",
            "mode": "mode_multi_abyss (终极多人 4P ×2, 5,000 组随机 5+5 Ban)",
            "interval_definition": "主区间为单次实抽所需刷新次数 Y 的精确 95% 预测区间 [P2.5, P97.5]（由几何混合分布精确 CDF 计算）；另附随机 Ban 波动导致的均值 95% 区间 [Ban_P2.5, Ban_P97.5]。",
        },
        "t1_t4_mean": {},
        "t1_t3_mean": {},
    }

    for scope_name, tier_fn in [
        ("t1_t4_mean", lambda n: [1, 2, 3] if n == 3 else [1, 2, 3, 4]),
        ("t1_t3_mean", lambda n: [1, 2, 3]),
    ]:
        print(f"\n================ {scope_name} ================")
        for n in range(3, 7):
            S_n = abyss_slots[n]
            tlist = tier_fn(n)
            tot4 = pool_4p[n]
            pts = []
            print(f"--- L{n} (slots={S_n}, tiers=T{tlist[0]}..T{tlist[-1]}) ---")
            for x in range(1, 9):
                N_rem = tot4 - 2 * x
                p_list = []
                ey_per_ban = np.zeros(N_BANS, dtype=np.float64)
                for t in tlist:
                    M = x * (copies_4p[t] - 2)
                    p_vec = exact_hit_prob_vec(N_rem, M, S_n)
                    p_list.append(p_vec)
                    ey_per_ban += (1.0 / p_vec) / len(tlist)
                p_mat = np.stack(p_list, axis=1)  # shape (N_BANS, len(tlist))
                mean_y = float(np.mean(ey_per_ban))
                ban_lo = float(np.percentile(ey_per_ban, 2.5))
                ban_hi = float(np.percentile(ey_per_ban, 97.5))
                p025 = exact_quantile_from_p(p_mat, 0.025)
                p50 = exact_quantile_from_p(p_mat, 0.50)
                p95 = exact_quantile_from_p(p_mat, 0.95)
                p975 = exact_quantile_from_p(p_mat, 0.975)
                pts.append({
                    "x": x,
                    "mean_rolls": round(mean_y, 2),
                    "pred_p025": p025,
                    "pred_p50": p50,
                    "pred_p95": p95,
                    "pred_p975": p975,
                    "ban_mean_p025": round(ban_lo, 2),
                    "ban_mean_p975": round(ban_hi, 2),
                })
                print(
                    f"  X={x}: mean={mean_y:5.2f}D | 单次95%区间=[{p025:2d}, {p975:2d}]D (中位{p50:2d}D, P95={p95:2d}D) "
                    f"| Ban均值95%=[{ban_lo:5.2f}, {ban_hi:5.2f}]D"
                )
            out[scope_name][f"L{n}"] = {
                "shop_level": n,
                "slots": S_n,
                "tiers": tlist,
                "mean_pool_4p": round(float(tot4.mean()), 1),
                "points": pts,
            }

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {dst}")


if __name__ == "__main__":
    main()
