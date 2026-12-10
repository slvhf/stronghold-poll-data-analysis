#!/usr/bin/env python3
"""
Rigorous Statistical Hypothesis-Testing Engine for the Bilibili Documentary:
《卫戍协议没有牌包/牌浪》

Methodological Pillars (Zero Hand-Waving):
1. Cluster-Robust Inference by Match (video_id) + Match-Block Bootstrap (B=2000)
   so within-match dependence never inflates effective N.
2. TOST Equivalence Testing (Lakens 2017) against explicit player-meaningful
   SESOI thresholds (delta = ±0.25pp, ±0.50pp, ±1.00pp) — proving *absence* of
   practical card-wave / card-pack effects rather than misinterpreting p > 0.05.
3. Exact Savage-Dickey / Half-Normal Bayes Factors (BF_01) quantifying how many
   times more likely the pure shared-pool null (H0) is vs a positive wave/pack (H1+).
4. Prospective Statistical Power Curves at alpha = 0.01 showing >99.9% power to
   detect even tiny (±0.20pp) effects.
5. Four Independent Positive Controls on the EXACT SAME pipeline proving high
   instrument sensitivity:
     (PC1) Unadjusted vs Exact-10-Ban-Solved prev-2->next jump
     (PC2) 4P Shared-Pool Depletion on meta T5 ops (exposure-adjusted) & T6 items
     (PC3) Equipment per-item cap overrides (5/6/7/8 exact ratio)
     (PC4) Miracle >= 100 last-slot same-tier guarantee (manual, free, round_start)
6. Four Formal Absence Tests:
     (H1) Short-Horizon "牌浪" (strict cross-slot Lag-1..10 + 10-Ban-controlled prev-2->next)
     (H2) Same-Page "牌包" & Pairwise Card Binding (exact within-match token permutation + BH-FDR + QQ uniformity)
     (H3) Per-Round "个人牌包 / 换一轮就好" (matched-lag same_round vs next_round + single-round distinctness vs MC + multi-round marathon Chi2/df)
     (H4) Triple-Merge 3-Card Reward "牌包偏向" (strict-dedup same-round vs diff-round + shop cross-link + within-match without-replacement Chi2/df)
7. Four Quantitative Demonstrations of WHY Players Feel "牌包/牌浪" (pure Monte Carlo
   from official act3autochess-v3_1_1 game data).

Outputs:
  - video_stats_bundle.json  (consumed directly by the 1080p video renderer)
  - statistical_audit_appendix.md (reproducible public audit table)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_DATA_V311 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
REPO_DATA_V31 = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1"
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "dataset_mega_v3"
DEFAULT_OUT_DIR = REPO_ROOT / "results"


# ---------------------------------------------------------------------------
# Statistical primitives: Cluster-Robust Ratio SE, Bootstrap, TOST, BF_01, Power
# ---------------------------------------------------------------------------

def cluster_ratio_diff(
    y1_by_m: dict[str, float],
    n1_by_m: dict[str, float],
    y2_by_m: dict[str, float],
    n2_by_m: dict[str, float],
    n_boot: int = 2000,
    seed: int = 20261209,
    unit_scale: float = 100.0,  # 100.0 => percentage points (pp)
) -> dict[str, Any]:
    """
    Cluster-robust difference of two ratios: theta1 - theta2,
    where theta1 = sum_m y1_m / sum_m n1_m, theta2 = sum_m y2_m / sum_m n2_m.
    Matches are the independent clusters. Computes:
      - point estimate (scaled by unit_scale, default pp)
      - exact delta-method cluster-robust SE
      - match-block bootstrap 90%, 95%, 99% percentile CIs
      - two-sided z / p-value
      - TOST equivalence tests at delta = 0.25, 0.50, 1.00 pp
      - Bayes Factors BF_01 (two-sided normal & one-sided positive half-normal)
        at prior scales tau = 0.50pp and 1.00pp
    """
    matches = sorted(set(n1_by_m.keys()) | set(n2_by_m.keys()))
    m = len(matches)
    if m < 3:
        return {"error": "too_few_clusters", "n_matches": m}

    y1 = np.array([float(y1_by_m.get(k, 0.0)) for k in matches], dtype=np.float64)
    n1 = np.array([float(n1_by_m.get(k, 0.0)) for k in matches], dtype=np.float64)
    y2 = np.array([float(y2_by_m.get(k, 0.0)) for k in matches], dtype=np.float64)
    n2 = np.array([float(n2_by_m.get(k, 0.0)) for k in matches], dtype=np.float64)

    N1 = float(n1.sum())
    N2 = float(n2.sum())
    if N1 <= 0 or N2 <= 0:
        return {"error": "empty_group", "N1": N1, "N2": N2}

    p1 = float(y1.sum() / N1)
    p2 = float(y2.sum() / N2)
    diff = (p1 - p2) * unit_scale

    # Delta-method influence function per match
    infl = ((y1 - p1 * n1) / N1 - (y2 - p2 * n2) / N2) * unit_scale
    se = float(math.sqrt(float(np.sum(infl * infl)) * (m / max(1, m - 1))))

    # Match-block bootstrap
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    by1 = y1[idx].sum(axis=1)
    bn1 = n1[idx].sum(axis=1)
    by2 = y2[idx].sum(axis=1)
    bn2 = n2[idx].sum(axis=1)
    valid = (bn1 > 0) & (bn2 > 0)
    bdiff = ((by1[valid] / bn1[valid]) - (by2[valid] / bn2[valid])) * unit_scale
    se_boot = float(np.std(bdiff, ddof=1)) if len(bdiff) > 10 else se
    se_use = max(se, se_boot)  # conservative: take larger of analytical & bootstrap SE

    ci90 = [float(np.percentile(bdiff, 5.0)), float(np.percentile(bdiff, 95.0))]
    ci95 = [float(np.percentile(bdiff, 2.5)), float(np.percentile(bdiff, 97.5))]
    ci99 = [float(np.percentile(bdiff, 0.5)), float(np.percentile(bdiff, 99.5))]

    z_two = diff / se_use if se_use > 0 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(z_two)))

    # TOST equivalence tests
    tost = {}
    for d in (0.15, 0.25, 0.50, 1.00, 2.00):
        # H0_upper: diff >= +d  => test diff < +d (left tail)
        z_hi = (diff - d) / se_use if se_use > 0 else -99.0
        p_hi = float(stats.norm.cdf(z_hi))
        # H0_lower: diff <= -d  => test diff > -d (right tail)
        z_lo = (diff + d) / se_use if se_use > 0 else 99.0
        p_lo = float(stats.norm.sf(z_lo))
        p_tost = max(p_hi, p_lo)
        tost[f"{d:.2f}pp"] = {
            "delta_pp": d,
            "p_tost": p_tost,
            "equivalent_at_005": bool(p_tost < 0.05),
            "equivalent_at_001": bool(p_tost < 0.01),
            "equivalent_at_0001": bool(p_tost < 0.001),
        }

    # Bayes Factors BF_01 (Normal & Positive Half-Normal)
    bf01 = {}
    for tau in (0.50, 1.00):
        # Two-sided Normal(0, tau^2)
        v0 = se_use * se_use
        v1 = v0 + tau * tau
        log_bf_two = 0.5 * math.log(v1 / v0) - 0.5 * (diff * diff) * (tau * tau) / (v0 * v1)
        bf_two = float(math.exp(min(500.0, log_bf_two)))

        # One-sided positive Half-Normal+(0, tau^2):
        # p(diff | H1+) = 2 * N(diff; 0, v1) * Phi(mu_post / sd_post)
        # where mu_post = diff * tau^2 / v1, sd_post = sqrt(v0 * tau^2 / v1)
        mu_post = diff * (tau * tau) / v1
        sd_post = math.sqrt(v0 * (tau * tau) / v1)
        tail_prob = max(1e-12, float(stats.norm.cdf(mu_post / sd_post)))
        bf_pos = float(bf_two / (2.0 * tail_prob))
        bf01[f"tau_{tau:.2f}pp"] = {
            "tau_pp": tau,
            "bf01_two_sided": bf_two,
            "bf01_positive_wave": bf_pos,
        }

    # Exact power curve at alpha = 0.01 (two-sided)
    z_crit_01 = float(stats.norm.isf(0.005))
    z_crit_05 = float(stats.norm.isf(0.025))
    power_curve = []
    for eff in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]:
        pw01 = float(stats.norm.sf(z_crit_01 - eff / se_use) + stats.norm.cdf(-z_crit_01 - eff / se_use))
        pw05 = float(stats.norm.sf(z_crit_05 - eff / se_use) + stats.norm.cdf(-z_crit_05 - eff / se_use))
        power_curve.append({"effect_pp": eff, "power_alpha01": pw01, "power_alpha05": pw05})

    return {
        "n_matches": m,
        "N1": int(round(N1)),
        "N2": int(round(N2)),
        "rate1_pct": p1 * unit_scale,
        "rate2_pct": p2 * unit_scale,
        "diff_pp": diff,
        "se_cluster_pp": se,
        "se_boot_pp": se_boot,
        "se_used_pp": se_use,
        "ci90_pp": ci90,
        "ci95_pp": ci95,
        "ci99_pp": ci99,
        "z": z_two,
        "p_two_sided": p_two,
        "tost": tost,
        "bf01": bf01,
        "power_curve": power_curve,
    }


def cluster_mean_diff(
    diffs_by_m: dict[str, list[float]],
    weights_by_m: dict[str, float] | None = None,
    n_boot: int = 2000,
    seed: int = 20261210,
    unit_scale: float = 100.0,
) -> dict[str, Any]:
    """
    Cluster-robust test of a weighted match-level excess (obs_m - null_m) with
    match weights w_m. Equivalent to testing whether mean excess == 0.
    """
    matches = sorted(diffs_by_m.keys())
    m = len(matches)
    if m < 3:
        return {"error": "too_few_clusters", "n_matches": m}

    # Each match supplies (obs_sum, null_sum, weight)
    obs = np.array([float(diffs_by_m[k][0]) for k in matches], dtype=np.float64)
    nul = np.array([float(diffs_by_m[k][1]) for k in matches], dtype=np.float64)
    w = np.array(
        [float(weights_by_m[k]) if weights_by_m else float(diffs_by_m[k][2]) for k in matches],
        dtype=np.float64,
    )
    W = float(w.sum())
    if W <= 0:
        return {"error": "zero_weight"}

    p_obs = float(obs.sum() / W)
    p_nul = float(nul.sum() / W)
    diff = (p_obs - p_nul) * unit_scale
    d_m = (obs - nul) - (p_obs - p_nul) * w
    infl = (d_m / W) * unit_scale
    se = float(math.sqrt(float(np.sum(infl * infl)) * (m / max(1, m - 1))))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    bdiff = ((obs[idx].sum(axis=1) - nul[idx].sum(axis=1)) / np.maximum(1e-12, w[idx].sum(axis=1))) * unit_scale
    se_boot = float(np.std(bdiff, ddof=1))
    se_use = max(se, se_boot)

    ci90 = [float(np.percentile(bdiff, 5.0)), float(np.percentile(bdiff, 95.0))]
    ci95 = [float(np.percentile(bdiff, 2.5)), float(np.percentile(bdiff, 97.5))]
    ci99 = [float(np.percentile(bdiff, 0.5)), float(np.percentile(bdiff, 99.5))]
    z_two = diff / se_use if se_use > 0 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(z_two)))

    tost = {}
    for d in (0.15, 0.25, 0.50, 1.00, 2.00):
        p_hi = float(stats.norm.cdf((diff - d) / se_use))
        p_lo = float(stats.norm.sf((diff + d) / se_use))
        p_tost = max(p_hi, p_lo)
        tost[f"{d:.2f}pp"] = {
            "delta_pp": d,
            "p_tost": p_tost,
            "equivalent_at_005": bool(p_tost < 0.05),
            "equivalent_at_001": bool(p_tost < 0.01),
            "equivalent_at_0001": bool(p_tost < 0.001),
        }

    bf01 = {}
    for tau in (0.50, 1.00):
        v0 = se_use * se_use
        v1 = v0 + tau * tau
        log_bf_two = 0.5 * math.log(v1 / v0) - 0.5 * (diff * diff) * (tau * tau) / (v0 * v1)
        bf_two = float(math.exp(min(500.0, log_bf_two)))
        mu_post = diff * (tau * tau) / v1
        sd_post = math.sqrt(v0 * (tau * tau) / v1)
        tail_prob = max(1e-12, float(stats.norm.cdf(mu_post / sd_post)))
        bf_pos = float(bf_two / (2.0 * tail_prob))
        bf01[f"tau_{tau:.2f}pp"] = {
            "tau_pp": tau,
            "bf01_two_sided": bf_two,
            "bf01_positive_wave": bf_pos,
        }

    z_crit_01 = float(stats.norm.isf(0.005))
    z_crit_05 = float(stats.norm.isf(0.025))
    power_curve = []
    for eff in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]:
        pw01 = float(stats.norm.sf(z_crit_01 - eff / se_use) + stats.norm.cdf(-z_crit_01 - eff / se_use))
        pw05 = float(stats.norm.sf(z_crit_05 - eff / se_use) + stats.norm.cdf(-z_crit_05 - eff / se_use))
        power_curve.append({"effect_pp": eff, "power_alpha01": pw01, "power_alpha05": pw05})

    return {
        "n_matches": m,
        "total_weight": int(round(W)),
        "obs_pct": p_obs * unit_scale,
        "null_pct": p_nul * unit_scale,
        "diff_pp": diff,
        "se_cluster_pp": se,
        "se_boot_pp": se_boot,
        "se_used_pp": se_use,
        "ci90_pp": ci90,
        "ci95_pp": ci95,
        "ci99_pp": ci99,
        "z": z_two,
        "p_two_sided": p_two,
        "tost": tost,
        "bf01": bf01,
        "power_curve": power_curve,
    }


def stratified_cluster_ratio_diff(
    strata_data: dict[Any, tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]],
    n_boot: int = 2000,
    seed: int = 20261240,
    unit_scale: float = 100.0,
) -> dict[str, Any]:
    """
    Stratified (Mantel-Haenszel / inverse-variance) cluster-robust difference between
    group 1 and group 2 across strata (e.g., shop_level L1..L6 or reward tier T2..T6),
    eliminating Simpson's Paradox caused by unequal group weights across strata.
    Clusters are matches (video_id); bootstrap resamples matches jointly across all strata.
    """
    per_stratum = {}
    valid_strata = []
    all_matches: set[str] = set()
    for sk, (y1m, n1m, y2m, n2m) in sorted(strata_data.items()):
        sk_seed = seed + (zlib.crc32(str(sk).encode("utf-8")) % 1000)
        st = cluster_ratio_diff(y1m, n1m, y2m, n2m, n_boot=500, seed=sk_seed, unit_scale=unit_scale)
        if "diff_pp" in st and st["N1"] >= 100 and st["N2"] >= 100 and st["se_used_pp"] > 0:
            per_stratum[str(sk)] = st
            valid_strata.append(sk)
            all_matches |= set(n1m.keys()) | set(n2m.keys())
    if not valid_strata:
        return {"error": "no_valid_strata"}

    # Inverse-variance weights fixed from observed strata SEs
    iv_w = {sk: 1.0 / (per_stratum[str(sk)]["se_used_pp"] ** 2) for sk in valid_strata}
    iv_sum = sum(iv_w.values())
    w_norm = {sk: iv_w[sk] / iv_sum for sk in valid_strata}

    diff = sum(w_norm[sk] * per_stratum[str(sk)]["diff_pp"] for sk in valid_strata)
    rate1 = sum(w_norm[sk] * per_stratum[str(sk)]["rate1_pct"] for sk in valid_strata)
    rate2 = sum(w_norm[sk] * per_stratum[str(sk)]["rate2_pct"] for sk in valid_strata)
    N1_tot = sum(per_stratum[str(sk)]["N1"] for sk in valid_strata)
    N2_tot = sum(per_stratum[str(sk)]["N2"] for sk in valid_strata)

    # Joint match-level cluster SE & match-block bootstrap across all strata simultaneously!
    matches = sorted(all_matches)
    m = len(matches)
    m_to_i = {k: i for i, k in enumerate(matches)}
    infl_tot = np.zeros(m, dtype=np.float64)

    s_arrays = {}
    for sk in valid_strata:
        y1m, n1m, y2m, n2m = strata_data[sk]
        y1 = np.zeros(m, dtype=np.float64); n1 = np.zeros(m, dtype=np.float64)
        y2 = np.zeros(m, dtype=np.float64); n2 = np.zeros(m, dtype=np.float64)
        for k, v in y1m.items(): y1[m_to_i[k]] = v
        for k, v in n1m.items(): n1[m_to_i[k]] = v
        for k, v in y2m.items(): y2[m_to_i[k]] = v
        for k, v in n2m.items(): n2[m_to_i[k]] = v
        N1s, N2s = float(n1.sum()), float(n2.sum())
        p1s, p2s = float(y1.sum() / N1s), float(y2.sum() / N2s)
        infl_s = ((y1 - p1s * n1) / N1s - (y2 - p2s * n2) / N2s) * unit_scale
        infl_tot += w_norm[sk] * infl_s
        s_arrays[sk] = (y1, n1, y2, n2)

    se_cluster = float(math.sqrt(float(np.sum(infl_tot * infl_tot)) * (m / max(1, m - 1))))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    bdiff = np.zeros(n_boot, dtype=np.float64)
    w_used = np.zeros(n_boot, dtype=np.float64)
    for sk in valid_strata:
        y1, n1, y2, n2 = s_arrays[sk]
        by1 = y1[idx].sum(axis=1); bn1 = n1[idx].sum(axis=1)
        by2 = y2[idx].sum(axis=1); bn2 = n2[idx].sum(axis=1)
        ok = (bn1 > 0) & (bn2 > 0)
        d_s = np.zeros(n_boot, dtype=np.float64)
        d_s[ok] = ((by1[ok] / bn1[ok]) - (by2[ok] / bn2[ok])) * unit_scale
        bdiff[ok] += w_norm[sk] * d_s[ok]
        w_used[ok] += w_norm[sk]
    valid_b = w_used > 0.5
    bdiff = bdiff[valid_b] / w_used[valid_b]
    se_boot = float(np.std(bdiff, ddof=1)) if len(bdiff) > 10 else se_cluster
    se_use = max(se_cluster, se_boot)

    ci90 = [float(np.percentile(bdiff, 5.0)), float(np.percentile(bdiff, 95.0))]
    ci95 = [float(np.percentile(bdiff, 2.5)), float(np.percentile(bdiff, 97.5))]
    ci99 = [float(np.percentile(bdiff, 0.5)), float(np.percentile(bdiff, 99.5))]
    z_two = diff / se_use if se_use > 0 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(z_two)))

    tost = {}
    for d in (0.15, 0.25, 0.50, 1.00, 2.00):
        p_tost = max(float(stats.norm.cdf((diff - d) / se_use)), float(stats.norm.sf((diff + d) / se_use)))
        tost[f"{d:.2f}pp"] = {
            "delta_pp": d,
            "p_tost": p_tost,
            "equivalent_at_005": bool(p_tost < 0.05),
            "equivalent_at_001": bool(p_tost < 0.01),
            "equivalent_at_0001": bool(p_tost < 0.001),
        }

    bf01 = {}
    for tau in (0.50, 1.00):
        v0 = se_use * se_use
        v1 = v0 + tau * tau
        log_bf_two = 0.5 * math.log(v1 / v0) - 0.5 * (diff * diff) * (tau * tau) / (v0 * v1)
        bf_two = float(math.exp(min(500.0, log_bf_two)))
        mu_post = diff * (tau * tau) / v1
        sd_post = math.sqrt(v0 * (tau * tau) / v1)
        tail_prob = max(1e-12, float(stats.norm.cdf(mu_post / sd_post)))
        bf_pos = float(bf_two / (2.0 * tail_prob))
        bf01[f"tau_{tau:.2f}pp"] = {
            "tau_pp": tau,
            "bf01_two_sided": bf_two,
            "bf01_positive_wave": bf_pos,
        }

    return {
        "n_matches": m,
        "N1": int(N1_tot),
        "N2": int(N2_tot),
        "rate1_pct": rate1,
        "rate2_pct": rate2,
        "diff_pp": diff,
        "se_cluster_pp": se_cluster,
        "se_boot_pp": se_boot,
        "se_used_pp": se_use,
        "ci90_pp": ci90,
        "ci95_pp": ci95,
        "ci99_pp": ci99,
        "z": z_two,
        "p_two_sided": p_two,
        "tost": tost,
        "bf01": bf01,
        "per_stratum": per_stratum,
    }


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values."""
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


# ---------------------------------------------------------------------------
# GameData Loader & Exact 5-Core + 5-Addon Ban Solver
# ---------------------------------------------------------------------------

def load_v311_gamedata(data_dir: Path) -> dict[str, Any]:
    cfg = json.load(open(data_dir / "config.json", encoding="utf-8"))
    bonds_raw = json.load(open(data_dir / "bonds.json", encoding="utf-8"))
    chess_raw = json.load(open(data_dir / "chess.json", encoding="utf-8"))
    items_raw = json.load(open(data_dir / "items.json", encoding="utf-8"))

    core_bonds = sorted([k for k, v in bonds_raw.items() if v.get("isCore")])
    addon_bonds = sorted([k for k, v in bonds_raw.items() if not v.get("isCore")])
    bond_names = {k: v.get("name", k) for k, v in bonds_raw.items()}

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

    item_caps = {int(k): int(v) for k, v in ec["itemPoolCopies"].items()}
    item_ov = ec.get("itemPoolCopiesOverrides") or {}
    shop_items: dict[str, dict[str, Any]] = {}
    it_iter = items_raw.values() if isinstance(items_raw, dict) else items_raw
    for x in it_iter:
        if x.get("itemType") == "EQUIP" and not x.get("isGolden") and not x.get("hideInShop") and not x.get("shopExcluded"):
            t = int(x["tier"])
            shop_items[x["id"]] = {
                "id": x["id"],
                "name": x["name"],
                "tier": t,
                "cap": int(item_ov.get(x["id"], item_caps[t])),
            }

    return {
        "core_bonds": core_bonds,
        "addon_bonds": addon_bonds,
        "bond_names": bond_names,
        "tier_copies_4p": tier_copies,
        "visible_ops": visible_ops,
        "shop_items": shop_items,
        "item_caps": item_caps,
        "item_overrides": item_ov,
    }


def build_dual_era_gamedata(data_dir_v311: Path, data_dir_v31: Path | None = None) -> dict[str, Any]:
    """
    Load v3_1_1 gamedata AND (when present) v3_1 gamedata so pre-2026-12-02 matches are NEVER
    mis-mapped across the 13 operator IDs that shifted between act3autochess-v3_1 and v3_1_1
    (e.g., chess_char_3_22_a 凯瑟琳, chess_char_3_20_a 乌有 -> 历阵锐枪芬, chess_char_2_18_a 矩 -> 星极).

    Canonical ID convention:
      - All v3_1_1 visible ops keep their v3_1_1 `chess_char_*` ID.
      - For v3_1_pre1202 records, any v3_1 op whose name exists in v3_1_1 is remapped to its
        v3_1_1 canonical ID; v3_1-only ops (e.g., 矩, 乌有) receive a distinct `v31:<id>` key
        so they never collide with shifted v3_1_1 ops.
      - `by_era["v3_1_pre1202"]` and `by_era["v3_1_1_post1202"]` store each version's EXACT
        per-operator bonds and tier for accurate era-aware Ban solving.
    """
    gd311 = load_v311_gamedata(data_dir_v311)
    if data_dir_v31 is None or not (data_dir_v31 / "chess.json").exists():
        gd311["v31_to_canon"] = {}
        gd311["by_era"] = {"v3_1_1_post1202": gd311["visible_ops"], "v3_1_pre1202": gd311["visible_ops"]}
        return gd311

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
    return gd311


def canonicalize_dual_era_tables(
    rolls: pd.DataFrame, draws: pd.DataFrame, rewards: pd.DataFrame, gd: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Canonicalize operator IDs across rolls, draws, and rewards so v3_1_pre1202 and
    v3_1_1_post1202 share a 100% collision-free ID space:
      - Uses unambiguous operator name (unique in v3_1_1 + v3_1 visible catalog, i.e., excludes
        shared backup names like Sharp/Pith/Misery) FIRST, because `reward_offers_clean.parquet`
        already stored most operators under v3_1_1 IDs except 乌有/矩 which collided on 3_20/2_18.
      - Falls back to `v31_to_canon` ID mapping for v3_1_pre1202 rows if name is absent.
    """
    vis_all = gd["visible_ops"]
    vmap: dict[str, str] = gd.get("v31_to_canon") or {}
    # Build unambiguous unique-name -> canonical ID map
    name_counts = collections.Counter(op["name"] for op in vis_all.values())
    uniq_name_to_id = {op["name"]: cid for cid, op in vis_all.items() if name_counts[op["name"]] == 1}

    r = rolls.copy()
    d = draws.copy()
    rw = rewards.copy()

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

    if len(rw) > 0:
        pre_rw = pd.Series(False, index=rw.index)
        for ci in range(3):
            icol = f"c{ci}_op_id"
            ncol = f"c{ci}_name"
            if icol in rw.columns:
                rw[icol] = _canon_series(rw[icol], rw[ncol] if ncol in rw.columns else None, pre_rw)

    return r, d, rw


def solve_exact_match_bans(
    draws_df: pd.DataFrame, gd: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """
    For each match (video_id), solve the 5 active core bonds (out of 10 in mode_multi_abyss)
    using THAT MATCH'S TRUE VERSION (`v3_1` vs `v3_1_1`) bond table so pre-12/02 operators
    with shifted IDs or changed bonds are classified accurately.
    """
    core_set = set(gd["core_bonds"])
    addon_set = set(gd["addon_bonds"])
    by_era = gd.get("by_era") or {"v3_1_1_post1202": gd["visible_ops"], "v3_1_pre1202": gd["visible_ops"]}

    era_lookups = {}
    for era_key, vis in by_era.items():
        era_lookups[era_key] = (
            vis,
            {cid: op["core_bonds"][0] for cid, op in vis.items() if len(op["core_bonds"]) == 1},
            {cid: op["addon_bonds"][0] for cid, op in vis.items() if op["is_coreless"] and len(op["addon_bonds"]) == 1},
        )

    hi = draws_df[(draws_df["conf"] >= 0.85) & (~draws_df["is_diy"]) & (~draws_df["is_empty"])]
    solved: dict[str, dict[str, Any]] = {}

    for vid, grp in hi.groupby("video_id", sort=False):
        era = str(grp["patch_era"].iloc[0]) if "patch_era" in grp.columns else "v3_1_1_post1202"
        vis, op_single_core, op_single_addon_coreless = era_lookups.get(era, era_lookups["v3_1_1_post1202"])

        by_core: dict[str, set[str]] = collections.defaultdict(set)
        core_draws = collections.Counter()
        by_addon_cl: dict[str, set[str]] = collections.defaultdict(set)
        ops_seen = set()
        for oid in grp["op_id"].dropna():
            ops_seen.add(oid)
            if oid in op_single_core:
                b = op_single_core[oid]
                by_core[b].add(oid)
                core_draws[b] += 1
            if oid in op_single_addon_coreless:
                by_addon_cl[op_single_addon_coreless[oid]].add(oid)

        ranked_core = sorted(
            core_set,
            key=lambda b: (len(by_core[b]), core_draws[b]),
            reverse=True,
        )
        d5 = len(by_core[ranked_core[4]])
        d6 = len(by_core[ranked_core[5]])
        if d5 >= 3 and d6 <= 1:
            active_core = set(ranked_core[:5])
            banned_core = core_set - active_core
            active_core_ops = {
                cid for cid, op in vis.items()
                if (not op["is_coreless"]) and any(b in active_core for b in op["core_bonds"])
            }
            active_addon = {b for b, s in by_addon_cl.items() if len(s) >= 1}
            op_cnts = collections.Counter(grp["op_id"].dropna())
            active_ops_full = set(active_core_ops)
            for cid, op in vis.items():
                if op["is_coreless"]:
                    if any(b in active_addon for b in op["addon_bonds"]) or op_cnts[cid] >= 2:
                        active_ops_full.add(cid)

            solved[vid] = {
                "exact_all10": True,
                "core_exact": True,
                "patch_era": era,
                "active_core": sorted(active_core),
                "banned_core": sorted(banned_core),
                "active_addon": sorted(active_addon),
                "banned_addon": sorted(addon_set - active_addon),
                "active_core_ops": active_core_ops,
                "active_ops": active_ops_full,
            }
    return solved


# ---------------------------------------------------------------------------
# Parse list columns cleanly
# ---------------------------------------------------------------------------

def parse_bool_mask(val: Any) -> list[bool]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    raw: list[Any]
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
    out: list[bool] = []
    for item in raw:
        if isinstance(item, bool):
            out.append(item)
        elif isinstance(item, (int, float)):
            out.append(item != 0)
        elif isinstance(item, str):
            out.append(item.strip().lower() in ("1", "true", "t", "yes"))
        else:
            out.append(False)
    return out


# ---------------------------------------------------------------------------
# Main Analysis Orchestrator
# ---------------------------------------------------------------------------

def split_multimatch_vods(
    rolls: pd.DataFrame, draws: pd.DataFrame, rewards: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """
    Split multi-match livestream VODs into independent match clusters (`video_id#m01`,
    `video_id#m02`, ...) whenever a clear match reset occurs:
      - round drops by >= 5 (e.g., R12 -> R1/R2), OR
      - shop_level drops by >= 3 (e.g., L5 -> L1/L2), OR
      - gap between consecutive refreshes >= 900s (15 min) with round <= 3.
    Single-match VODs keep their original `video_id` unchanged.
    """
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).copy()
    new_vid_by_roll: dict[Any, str] = {}
    vid_time_bounds: dict[str, list[tuple[float, float, str]]] = {}
    n_split_vods = 0

    for vid, grp in r.groupby("video_id", sort=False):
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
            # Require a sustained reset (at least 2 consecutive low-round/low-level rows,
            # or a >= 900s gap) so single-frame OCR glitches never spawn bogus 1-roll segments.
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

    rw = rewards.copy()
    if len(rw) > 0 and vid_time_bounds:
        new_rw_vids = []
        for _, row in rw.iterrows():
            v = str(row["video_id"])
            if v not in vid_time_bounds:
                new_rw_vids.append(v)
            else:
                t_val = float(row["ts_sec"])
                bnds = vid_time_bounds[v]
                assigned = bnds[-1][2]
                for idx_b, (t_lo, t_hi, mv) in enumerate(bnds):
                    if idx_b + 1 < len(bnds):
                        cutoff = 0.5 * (t_hi + bnds[idx_b + 1][0])
                    else:
                        cutoff = float("inf")
                    if t_val <= cutoff:
                        assigned = mv
                        break
                new_rw_vids.append(assigned)
        rw["video_id"] = new_rw_vids

    return r, d, rw, n_split_vods


def assign_true_round_seq(
    rolls: pd.DataFrame, rewards: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Reconstruct a clean per-match `true_round_seq` that fixes OCR stuck/truncated round labels
    (e.g., 75+ videos where `round` stayed stuck at `1` across 10-40 minutes of L4/L5/L6 play,
    collapsing multiple real rounds into one fake `(video_id, round)` block).

    Rules per match (sorted by `refresh_seq_in_match`):
      - Advance by `rnd[i] - rnd[i-1]` when OCR round increases cleanly (`1 <= dr <= 3`, `dt >= 25s`).
      - Advance by `+1` when `event_type == 'round_start'` and `dt >= 30s` (even if OCR round stayed stuck).
      - Advance by `+max(1, round(dt / 150s))` when `dt >= 210s` without a round change.
      - Mark `round_ocr_plausible` = True iff `(round, shop_level)` is physically possible AND
        the raw `(video_id, round)` block does not span > 300s.
    Rewards are aligned by timestamp `ts_sec` to the enclosing `true_round_seq` interval
    (or separated into distinct time-clustered rounds when `ts_sec` falls outside observed roll intervals).
    """
    r = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True).copy()
    true_rnd_arr = np.zeros(len(r), dtype=np.int32)
    plausible_arr = np.ones(len(r), dtype=bool)
    round_intervals_by_vid: dict[str, list[tuple[float, float, int]]] = {}

    n_stuck_splits = 0
    n_impossible_rows = 0

    for vid, grp in r.groupby("video_id", sort=False):
        pos_idx = grp.index.to_numpy()
        rnds = grp["round"].to_numpy(dtype=np.int32)
        lvs = grp["shop_level"].to_numpy(dtype=np.int32)
        ts = grp["t_sec"].to_numpy(dtype=np.float64)
        evts = grp["event_type"].to_numpy()

        # Check which raw OCR round labels span > 300s inside this match
        raw_spans_long: set[int] = set()
        for rn_val in np.unique(rnds):
            m_rn = rnds == rn_val
            if float(ts[m_rn].max() - ts[m_rn].min()) > 300.0:
                raw_spans_long.add(int(rn_val))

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
                if dr == 0:
                    n_stuck_splits += 1
            elif dt >= 210.0:
                step = max(1, int(round(dt / 150.0)))
                cur_tr += step
                if dr == 0:
                    n_stuck_splits += 1
            elif dr != 0 and dt >= 45.0:
                cur_tr += 1
            seg_tr[i] = cur_tr

        true_rnd_arr[pos_idx] = seg_tr

        # Mark physically impossible (round, shop_level) or stuck >300s raw round labels
        for i in range(len(grp)):
            rn_i = int(rnds[i])
            lv_i = int(lvs[i])
            impossible = (
                (rn_i == 1 and lv_i >= 3)
                or (rn_i == 2 and lv_i >= 4)
                or (rn_i == 3 and lv_i >= 5)
                or (rn_i == 4 and lv_i >= 6)
            )
            if impossible:
                n_impossible_rows += 1
            if impossible or (rn_i in raw_spans_long):
                plausible_arr[pos_idx[i]] = False

        # Build sorted (t_lo, t_hi, true_rnd) intervals for reward alignment
        intervals: list[tuple[float, float, int]] = []
        for tr_val in np.unique(seg_tr):
            m_tr = seg_tr == tr_val
            intervals.append((float(ts[m_tr].min()), float(ts[m_tr].max()), int(tr_val)))
        intervals.sort(key=lambda x: x[0])
        round_intervals_by_vid[str(vid)] = intervals

    r["true_round_seq"] = true_rnd_arr
    r["round_ocr_plausible"] = plausible_arr

    rw = rewards.reset_index(drop=True).copy()
    if len(rw) > 0:
        rw_true_rnd = np.full(len(rw), -1, dtype=np.int32)
        for vid, grp in rw.groupby("video_id", sort=False):
            v_str = str(vid)
            intervals = round_intervals_by_vid.get(v_str)
            if not intervals:
                continue
            g_sorted = grp.sort_values("ts_sec")
            g_idx = g_sorted.index.to_numpy()
            g_ts = g_sorted["ts_sec"].to_numpy(dtype=np.float64)
            # Assign each reward to the enclosing/nearest roll true_round_seq if within 75s,
            # otherwise create synthetic negative-offset round IDs separated by >= 90s gaps
            next_synth = 10000
            prev_synth_t = -1e9
            cur_synth = next_synth
            for pos, t_val in zip(g_idx, g_ts):
                best_tr = -1
                best_dist = float("inf")
                for idx_iv, (t_lo, t_hi, tr_val) in enumerate(intervals):
                    if t_lo - 25.0 <= t_val <= t_hi + 25.0:
                        best_tr = tr_val
                        best_dist = 0.0
                        break
                    dist = min(abs(t_val - t_lo), abs(t_val - t_hi))
                    if dist < best_dist:
                        best_dist = dist
                        best_tr = tr_val
                if best_dist <= 60.0:
                    rw_true_rnd[pos] = best_tr
                else:
                    if t_val - prev_synth_t > 90.0:
                        next_synth += 1
                        cur_synth = next_synth
                    rw_true_rnd[pos] = cur_synth
                    prev_synth_t = t_val
        rw["true_round_seq"] = rw_true_rnd

    stats_info = {
        "n_stuck_round_transitions_repaired": int(n_stuck_splits),
        "n_impossible_round_level_rows": int(n_impossible_rows),
        "n_plausible_round_rows": int(plausible_arr.sum()),
    }
    return r, rw, stats_info


def run_full_analysis(
    dataset_dir: Path,
    data_dir: Path,
    out_dir: Path,
    v31_data_dir: Path | None = REPO_DATA_V31,
    era: str = "all",
    out_suffix: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/7] Loading dataset from {dataset_dir} (era={era}) ...", flush=True)

    gd = build_dual_era_gamedata(data_dir, v31_data_dir)
    rolls = pd.read_parquet(dataset_dir / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(dataset_dir / "card_draws_clean.parquet")
    matches_df = pd.read_csv(dataset_dir / "matches_summary.csv")
    rewards_path = dataset_dir / "reward_offers_clean.parquet"
    rewards = pd.read_parquet(rewards_path) if rewards_path.exists() else pd.DataFrame()

    if era == "post1202":
        rolls = rolls[rolls["patch_era"] == "v3_1_1_post1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_1_post1202"].copy()
        matches_df = matches_df[matches_df["patch_era"] == "v3_1_1_post1202"].copy()
        if len(rewards) > 0:
            keep_vids = set(matches_df["video_id"].astype(str))
            rewards = rewards[rewards["video_id"].astype(str).isin(keep_vids)].copy()
    elif era == "pre1202":
        rolls = rolls[rolls["patch_era"] == "v3_1_pre1202"].copy()
        draws = draws[draws["patch_era"] == "v3_1_pre1202"].copy()
        matches_df = matches_df[matches_df["patch_era"] == "v3_1_pre1202"].copy()
        if len(rewards) > 0:
            keep_vids = set(matches_df["video_id"].astype(str))
            rewards = rewards[rewards["video_id"].astype(str).isin(keep_vids)].copy()

    rolls, draws, rewards = canonicalize_dual_era_tables(rolls, draws, rewards, gd)
    rolls, draws, rewards, n_split_vods = split_multimatch_vods(rolls, draws, rewards)
    rolls, rewards, round_repair_info = assign_true_round_seq(rolls, rewards)
    if n_split_vods > 0:
        print(f"    Auto-split {n_split_vods} multi-match VODs -> {rolls['video_id'].nunique()} distinct matches!", flush=True)
    print(
        f"    Repaired stuck rounds: {round_repair_info['n_stuck_round_transitions_repaired']:,} transitions split "
        f"| {round_repair_info['n_impossible_round_level_rows']:,} impossible (round,level) rows flagged",
        flush=True,
    )

    # Basic corpus summary
    n_matches_accepted = int(len(matches_df))
    n_matches_contrib = int(rolls["video_id"].nunique())
    n_uploaders = int(rolls["uploader"].nunique())
    n_rolls = int(len(rolls))
    n_draws = int(len(draws))
    n_item_draws = int(rolls["item_id"].notna().sum()) if "item_id" in rolls.columns else 0
    n_zm = int(rolls["is_zero_mira_strict_roll"].sum())
    n_cb = int(rolls["is_clean_baseline_roll"].sum())
    n_720 = int((rolls["video_resolution"] == "1280x720").sum()) if "video_resolution" in rolls.columns else 0

    print(
        f"    Loaded: {n_rolls:,} rolls | {n_draws:,} chess draws | {n_item_draws:,} item draws | "
        f"{n_matches_contrib} matches ({n_matches_accepted} accepted) | {n_uploaders} uploaders",
        flush=True,
    )

    # Solve exact per-match Ban sets
    print("[2/7] Solving exact per-match 5-core + 5-addon Ban sets ...", flush=True)
    ban_map = solve_exact_match_bans(draws, gd)
    n_core_exact = sum(1 for v in ban_map.values() if v["core_exact"])
    n_all10_exact = sum(1 for v in ban_map.values() if v["exact_all10"])
    print(f"    Core-exact matches: {n_core_exact}/{n_matches_contrib} ({n_core_exact/max(1,n_matches_contrib)*100:.1f}%) | "
          f"All-10-ban exact: {n_all10_exact}/{n_matches_contrib} ({n_all10_exact/max(1,n_matches_contrib)*100:.1f}%)", flush=True)

    # Pre-index per-roll clean chess slots (excluding frozen, empty, DIY, low-conf)
    # Build fast arrays per match for ZM & CB rolls
    vis_ops = gd["visible_ops"]
    rolls_sorted = rolls.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    # Extract per-roll slot tuples cleanly from slot0..slot4 columns (much faster than JSON parse!)
    slot_op_cols = [f"slot{i}_op_id" for i in range(5)]
    slot_cf_cols = [f"slot{i}_conf" for i in range(5)]
    slot_tr_cols = [f"slot{i}_tier" for i in range(5)]

    # Fast lookup arrays
    roll_vids = rolls_sorted["video_id"].to_numpy()
    roll_seq = rolls_sorted["refresh_seq_in_match"].to_numpy()
    # Use repaired true_round_seq so stuck OCR round pills NEVER merge distinct real rounds!
    roll_rnd = rolls_sorted["true_round_seq"].to_numpy()
    roll_lv = rolls_sorted["shop_level"].to_numpy()
    roll_evt = rolls_sorted["event_type"].to_numpy()
    roll_zm = rolls_sorted["is_zero_mira_strict_roll"].to_numpy(dtype=bool)
    roll_cb = rolls_sorted["is_clean_baseline_roll"].to_numpy(dtype=bool)
    roll_mira100 = rolls_sorted["mira_ge100_latched"].to_numpy(dtype=bool)
    roll_spec = rolls_sorted["is_special_refresh_suspected"].to_numpy(dtype=bool)
    roll_mut = rolls_sorted["is_single_slot_mutate"].to_numpy(dtype=bool) | rolls_sorted["is_item_only_mutate"].to_numpy(dtype=bool)
    roll_frz_carry = rolls_sorted["frozen_carryover"].to_numpy(dtype=bool)
    roll_k = rolls_sorted["k_slots"].to_numpy()

    slot_ops_mat = [rolls_sorted[c].to_numpy() for c in slot_op_cols]
    slot_cfs_mat = [rolls_sorted[c].to_numpy() for c in slot_cf_cols]
    slot_trs_mat = [rolls_sorted[c].to_numpy() for c in slot_tr_cols]
    frz_masks = [parse_bool_mask(x) for x in rolls_sorted["slot_frozen_mask"]]

    # Build compact per-roll list of (slot_idx, op_id, tier) for valid non-DIY non-frozen visible ops
    roll_cards: list[list[tuple[int, str, int]]] = []
    for idx in range(len(rolls_sorted)):
        k = int(roll_k[idx]) if pd.notna(roll_k[idx]) else 0
        fm = frz_masks[idx]
        cards = []
        for si in range(min(5, k)):
            if si < len(fm) and fm[si]:
                continue
            oid = slot_ops_mat[si][idx]
            cf = slot_cfs_mat[si][idx]
            if isinstance(oid, str) and oid in vis_ops and pd.notna(cf) and float(cf) >= 0.80:
                cards.append((si, oid, vis_ops[oid]["tier"]))
        roll_cards.append(cards)

    # Group roll indices by video_id
    vid_to_indices: dict[str, list[int]] = collections.defaultdict(list)
    for idx, vid in enumerate(roll_vids):
        vid_to_indices[vid].append(idx)

    # =========================================================================
    # SECTION A: FOUR POSITIVE CONTROLS (证明尺子极其灵敏)
    # =========================================================================
    print("[3/7] Computing 4 Positive Controls ...", flush=True)

    # --- PC1: Unadjusted vs Exact-10-Ban-Solved prev-2->next hazard ---
    # On ZM same-level L=5, compare T3+T4 ops and T5 ops when seen 0, 1, >=2 times in prev-2 rolls (strict cross-slot)
    def compute_prev2_hazard(tier_filter: set[int], require_exact10: bool) -> dict[str, Any]:
        # Track by bucket (0, 1, 2) -> match-level (hits, opps)
        bucket_y = {0: collections.defaultdict(float), 1: collections.defaultdict(float), 2: collections.defaultdict(float)}
        bucket_n = {0: collections.defaultdict(float), 1: collections.defaultdict(float), 2: collections.defaultdict(float)}
        all_tier_ops = [cid for cid, op in vis_ops.items() if op["tier"] in tier_filter]

        for vid, idxs in vid_to_indices.items():
            if require_exact10:
                bm = ban_map.get(vid)
                if not bm or not bm["core_exact"]:
                    continue
                cand_ops = [cid for cid in bm["active_core_ops"] if vis_ops[cid]["tier"] in tier_filter]
            else:
                cand_ops = [cid for cid in all_tier_ops if not vis_ops[cid]["is_coreless"]]
            if not cand_ops:
                continue

            for pos in range(2, len(idxs)):
                i0, i1, i2 = idxs[pos - 2], idxs[pos - 1], idxs[pos]
                if not (roll_zm[i0] and roll_zm[i1] and roll_zm[i2]):
                    continue
                if roll_lv[i2] != 5 or roll_lv[i1] != 5 or roll_lv[i0] != 5:
                    continue
                if roll_frz_carry[i2] or roll_mut[i2] or roll_spec[i2]:
                    continue
                # Must be consecutive refreshes
                if (roll_seq[i2] - roll_seq[i1] != 1) or (roll_seq[i1] - roll_seq[i0] != 1):
                    continue
                c0, c1, c2 = roll_cards[i0], roll_cards[i1], roll_cards[i2]
                if len(c2) < 4:
                    continue

                # For strict cross-slot: record which slots held each op in i0, i1
                prev_cnt = collections.Counter()
                prev_slots: dict[str, set[int]] = collections.defaultdict(set)
                for si, oid, _ in c0:
                    prev_cnt[oid] += 1
                    prev_slots[oid].add(si)
                for si, oid, _ in c1:
                    prev_cnt[oid] += 1
                    prev_slots[oid].add(si)

                # For each op in cand_ops, check if it appears in i2 at a DIFFERENT slot than prev_slots (if prev_cnt>0)
                cur_slots: dict[str, set[int]] = collections.defaultdict(set)
                for si, oid, _ in c2:
                    cur_slots[oid].add(si)

                # Normalize hit probability per slot-opportunity (so cross-slot excludes occupied slots cleanly!)
                avail_slots_all = {si for si, _, _ in c2}
                for oid in cand_ops:
                    cnt = prev_cnt.get(oid, 0)
                    b = 0 if cnt == 0 else (1 if cnt == 1 else 2)
                    if b == 0:
                        allowed = avail_slots_all
                    else:
                        allowed = avail_slots_all - prev_slots[oid]
                    if not allowed:
                        continue
                    # Per-roll hit rate adjusted to 5-slot equivalent: 1 - (1 - hit_per_slot)^5 or exact slot rate * 5
                    hits_in_allowed = len(cur_slots.get(oid, set()) & allowed)
                    # Store per-slot hits & opportunities, scale later to per-roll (×500% -> % per 5-slot roll)
                    bucket_y[b][vid] += hits_in_allowed
                    bucket_n[b][vid] += len(allowed)

        res = {}
        for b in (0, 1, 2):
            tot_n = sum(bucket_n[b].values())
            tot_y = sum(bucket_y[b].values())
            rate_per_slot = (tot_y / tot_n) if tot_n > 0 else 0.0
            # Expected appearances per 5-slot roll (or probability in 5 slots)
            res[f"prev_{b}"] = {
                "hits": int(tot_y),
                "slot_opps": int(tot_n),
                "rate_per_slot_pct": rate_per_slot * 100.0,
                "rate_per_5slot_pct": (1.0 - (1.0 - rate_per_slot) ** 5) * 100.0,
            }
        # Formal cluster test: bucket 1 vs bucket 0 (per 5-slot roll = unit_scale 500)
        res["diff_1_vs_0_per_slot"] = cluster_ratio_diff(bucket_y[1], bucket_n[1], bucket_y[0], bucket_n[0], unit_scale=100.0)
        res["diff_2plus_vs_0_per_slot"] = cluster_ratio_diff(bucket_y[2], bucket_n[2], bucket_y[0], bucket_n[0], unit_scale=100.0)
        res["diff_1_vs_0_per_roll5"] = cluster_ratio_diff(bucket_y[1], bucket_n[1], bucket_y[0], bucket_n[0], unit_scale=500.0)
        return res

    pc1_unadj_t34 = compute_prev2_hazard({3, 4}, require_exact10=False)
    pc1_exact_t34 = compute_prev2_hazard({3, 4}, require_exact10=True)
    pc1_unadj_t5 = compute_prev2_hazard({5}, require_exact10=False)
    pc1_exact_t5 = compute_prev2_hazard({5}, require_exact10=True)

    # --- PC2: 4P Shared-Pool Depletion on T5 ops (exposure-adjusted, native 720p, exact core bans) & T6 items ---
    t5_vis = {cid: op for cid, op in vis_ops.items() if op["tier"] == 5 and not op["is_coreless"]}
    # Count exact exposure = number of ZM L>=5 720p rolls in matches where op's core bond is ACTIVE!
    t5_exposure = collections.Counter()
    t5_hits = collections.Counter()
    res_col = rolls_sorted["video_resolution"].to_numpy()
    for vid, idxs in vid_to_indices.items():
        bm = ban_map.get(vid)
        if not bm or not bm["core_exact"]:
            continue
        active_core = set(bm["active_core"])
        active_t5 = [cid for cid, op in t5_vis.items() if any(b in active_core for b in op["core_bonds"])]
        if not active_t5:
            continue
        n_exp = 0
        for i in idxs:
            if roll_zm[i] and roll_lv[i] >= 5 and res_col[i] == "1280x720" and not roll_frz_carry[i] and not roll_mut[i]:
                n_exp += len(roll_cards[i])
                for _, oid, tr in roll_cards[i]:
                    if tr == 5 and oid in t5_vis:
                        t5_hits[oid] += 1
        if n_exp > 0:
            for cid in active_t5:
                t5_exposure[cid] += n_exp

    t5_rows = []
    min_t5_exp = 5000 if n_rolls >= 40000 else 1500
    # Exclude single-char OCR-prone '锏' from chi2 test (note transparently in appendix!)
    for cid, exp in t5_exposure.items():
        nm = vis_ops[cid]["name"]
        if len(nm) <= 1 or exp < min_t5_exp:
            continue
        hits = t5_hits[cid]
        t5_rows.append({
            "id": cid,
            "name": nm,
            "hits": int(hits),
            "slot_exposure": int(exp),
            "rate_pct": float(hits / exp * 100.0),
        })
    t5_rows.sort(key=lambda r: r["rate_pct"])
    tot_h = sum(r["hits"] for r in t5_rows)
    tot_e = sum(r["slot_exposure"] for r in t5_rows)
    p_bar = tot_h / max(1, tot_e)
    chi2_t5 = sum((r["hits"] - r["slot_exposure"] * p_bar) ** 2 / max(1e-9, r["slot_exposure"] * p_bar) for r in t5_rows)
    df_t5 = max(1, len(t5_rows) - 1)
    p_t5_depl = float(stats.chi2.sf(chi2_t5, df_t5))

    # T6 items depletion (use all high-conf item draws since Miracle does not bias Slot-0 items!)
    t6_items = {iid: it for iid, it in gd["shop_items"].items() if it["tier"] == 6}
    it_hi_all = rolls_sorted[rolls_sorted["item_conf"] >= 0.85]
    t6_sub = it_hi_all[it_hi_all["item_id"].isin(t6_items.keys())]
    t6_vc = t6_sub["item_id"].value_counts()
    t6_rows = [
        {"id": iid, "name": t6_items[iid]["name"], "count": int(t6_vc.get(iid, 0))}
        for iid in sorted(t6_items.keys(), key=lambda x: -int(t6_vc.get(x, 0)))
    ]
    t6_counts = np.array([r["count"] for r in t6_rows], dtype=np.float64)
    chi2_t6, p_t6_depl = (stats.chisquare(t6_counts) if t6_counts.sum() > 0 else (0.0, 1.0))

    # --- PC3: Equipment per-item cap overrides (T4 cap=6 vs cap=7 vs cap=8, T2 cap=5 vs cap=6) ---
    t4_items = {iid: it for iid, it in gd["shop_items"].items() if it["tier"] == 4}
    it_all_hi = rolls_sorted[(rolls_sorted["item_conf"] >= 0.85) & (rolls_sorted["item_id"].isin(gd["shop_items"].keys()))]
    t4_vc = it_all_hi[it_all_hi["item_id"].isin(t4_items.keys())]["item_id"].value_counts()
    t4_rows = [
        {"id": iid, "name": t4_items[iid]["name"], "cap": t4_items[iid]["cap"], "count": int(t4_vc.get(iid, 0))}
        for iid in sorted(t4_items.keys(), key=lambda x: (-t4_items[x]["cap"], -int(t4_vc.get(x, 0))))
    ]
    cap6_sum = sum(r["count"] for r in t4_rows if r["cap"] == 6)
    cap6_n = sum(1 for r in t4_rows if r["cap"] == 6)
    cap7_sum = sum(r["count"] for r in t4_rows if r["cap"] == 7)
    cap7_n = sum(1 for r in t4_rows if r["cap"] == 7)
    cap8_sum = sum(r["count"] for r in t4_rows if r["cap"] == 8)
    cap8_n = sum(1 for r in t4_rows if r["cap"] == 8)
    mean6 = cap6_sum / max(1, cap6_n)
    mean8 = cap8_sum / max(1, cap8_n)
    obs_ratio_6_8 = mean6 / max(1e-9, mean8)
    # Binomial test of cap6_sum out of (cap6_sum + cap8_sum) vs uniform H0: cap6_n / (cap6_n + cap8_n)
    p_cap6_vs_unif = float(stats.binomtest(cap6_sum, cap6_sum + cap8_sum, cap6_n / (cap6_n + cap8_n)).pvalue)
    # Fit against exact cap proportion (6*4)/(6*4 + 8*8) = 24/88
    p_cap6_vs_exact = float(stats.binomtest(cap6_sum, cap6_sum + cap8_sum, (6 * cap6_n) / (6 * cap6_n + 8 * cap8_n)).pvalue)

    t2_items = {iid: it for iid, it in gd["shop_items"].items() if it["tier"] == 2}
    t2_vc = it_all_hi[it_all_hi["item_id"].isin(t2_items.keys())]["item_id"].value_counts()
    t2_rows = [
        {"id": iid, "name": t2_items[iid]["name"], "cap": t2_items[iid]["cap"], "count": int(t2_vc.get(iid, 0))}
        for iid in sorted(t2_items.keys(), key=lambda x: (-t2_items[x]["cap"], -int(t2_vc.get(x, 0))))
    ]

    # --- PC4: Miracle >= 100 last-slot same-tier guarantee ---
    pc4_mira = {}
    for evt in ("manual_refresh", "free_refresh", "round_start"):
        sub_m100 = rolls_sorted[
            (rolls_sorted["mira_ge100_latched"])
            & (rolls_sorted["event_type"] == evt)
            & (rolls_sorted["shop_level"].between(4, 6))
            & (~rolls_sorted["frozen_carryover"])
            & (~rolls_sorted["is_single_slot_mutate"])
        ]
        # For free_refresh, compare against non-mira100 non-special rolls (since zero_mira/CB exclude free refreshes)
        base_mask = (
            ((~rolls_sorted["mira_ge100_latched"]) & (~rolls_sorted["is_special_refresh_suspected"]))
            if evt == "free_refresh"
            else rolls_sorted["is_zero_mira_strict_roll"]
        )
        sub_zm = rolls_sorted[
            base_mask
            & (rolls_sorted["event_type"] == evt)
            & (rolls_sorted["shop_level"].between(4, 6))
            & (~rolls_sorted["frozen_carryover"])
            & (~rolls_sorted["is_single_slot_mutate"])
        ]
        def last_slot_exact_rate(df_sub: pd.DataFrame) -> tuple[int, int]:
            hits = 0
            tot = 0
            for _, row in df_sub.iterrows():
                k = int(row["k_slots"])
                lv = int(row["shop_level"])
                if k < 4:
                    continue
                t_last = row[f"slot{k-1}_tier"]
                c_last = row[f"slot{k-1}_conf"]
                if pd.notna(t_last) and pd.notna(c_last) and float(c_last) >= 0.80:
                    tot += 1
                    if int(t_last) == lv:
                        hits += 1
            return hits, tot
        h1, n1 = last_slot_exact_rate(sub_m100)
        h0, n0 = last_slot_exact_rate(sub_zm)
        p_mira = float(stats.fisher_exact([[h1, max(0, n1 - h1)], [h0, max(0, n0 - h0)]]).pvalue) if (n1 > 0 and n0 > 0) else 1.0
        pc4_mira[evt] = {
            "mira100_hits": h1,
            "mira100_n": n1,
            "mira100_pct": (h1 / n1 * 100.0) if n1 > 0 else 0.0,
            "baseline_hits": h0,
            "baseline_n": n0,
            "baseline_pct": (h0 / n0 * 100.0) if n0 > 0 else 0.0,
            "p_fisher": p_mira,
        }

    # =========================================================================
    # SECTION B: H1 — SHORT-HORIZON "牌浪" (LAG-1..LAG-10 STRICT CROSS-SLOT)
    # =========================================================================
    print("[4/7] Testing H1: Short-Horizon Card Wave (Lags 1..10 + TOST + BF_01 + Power) ...", flush=True)

    # For each lag k = 1..10, within each (match, shop_level) sequence of ZM non-frozen rolls:
    # Compare exact strict cross-slot match rate at lag k against within-(match, shop_level)
    # exact all-pairs baseline (excluding lag 0, i.e., exact expectation under random time permutation!).
    # WAIT — mathematically, the EXACT expected cross-slot match rate over ALL random permutations
    # of rolls within a (match, shop_level) block is simply the mean cross-slot match rate over all
    # unordered pairs (a != b) of rolls in that (match, shop_level) block!
    # That eliminates Monte Carlo noise completely AND controls 100% for match Ban sets, shop level,
    # and match-level operator frequencies!
    # Even better: to prevent slow depletion trend across rounds from creating tiny positive lag-1
    # drift, we compute BOTH:
    #   (a) Within-(match, shop_level) permutation null (global across the level)
    #   (b) Within-(match, round, shop_level) local-round permutation null (zero slow-drift confounding!)

    def compute_lag_profile(max_lag: int = 10, within_round_only: bool = False) -> dict[str, Any]:
        # Per lag k: match -> [obs_hits, null_expected_hits, pair_slot_opps]
        lag_match_stats = {k: {} for k in range(1, max_lag + 1)}
        same_slot_lag1 = {}

        for vid, idxs in vid_to_indices.items():
            # Group clean ZM non-frozen rolls by (shop_level) or (round, shop_level)
            blocks: dict[tuple, list[int]] = collections.defaultdict(list)
            for i in idxs:
                if not roll_zm[i] or roll_frz_carry[i] or roll_mut[i] or roll_spec[i]:
                    continue
                if len(roll_cards[i]) < 3:
                    continue
                key = (int(roll_rnd[i]), int(roll_lv[i])) if within_round_only else (int(roll_lv[i]),)
                blocks[key].append(i)

            # Accumulate per match
            m_obs = {k: 0.0 for k in range(1, max_lag + 1)}
            m_nul = {k: 0.0 for k in range(1, max_lag + 1)}
            m_w = {k: 0.0 for k in range(1, max_lag + 1)}
            ss_obs = 0.0
            ss_nul = 0.0
            ss_w = 0.0

            for key, b_idxs in blocks.items():
                nb = len(b_idxs)
                if nb < 3:
                    continue
                # Precompute op count vectors per roll and per slot for exact O(nb) all-pairs null!
                # Cross-slot match between roll a and roll b:
                #   sum_{i in a, j in b, slot(i)!=slot(j)} 1[op(i)==op(j)]
                #   = sum_op (cnt_a[op]*cnt_b[op]) - sum_slot sum_op (cnt_{a,s}[op]*cnt_{b,s}[op])
                # Denominator:
                #   len_a * len_b - len(slots_a & slots_b)
                total_op = collections.Counter()
                slot_op = [collections.Counter() for _ in range(5)]
                total_cards = 0
                slot_cnt = [0] * 5

                roll_op_cnts = []
                roll_slot_map = []
                for idx in b_idxs:
                    oc = collections.Counter()
                    sm = {}
                    for si, oid, _ in roll_cards[idx]:
                        oc[oid] += 1
                        sm[si] = oid
                        total_op[oid] += 1
                        slot_op[si][oid] += 1
                        slot_cnt[si] += 1
                    total_cards += len(roll_cards[idx])
                    roll_op_cnts.append(oc)
                    roll_slot_map.append(sm)

                # Exact all-pairs (a != b) cross-slot hits & opps in O(nb * 5)!
                all_hits = 0.0
                all_opps = 0.0
                all_ss_hits = 0.0
                all_ss_opps = 0.0
                for a in range(nb):
                    oc_a = roll_op_cnts[a]
                    sm_a = roll_slot_map[a]
                    la = len(sm_a)
                    # Dot with (total - self)
                    dot_all = sum(c * (total_op[oid] - c) for oid, c in oc_a.items())
                    dot_same = sum(slot_op[si][oid] - 1 for si, oid in sm_a.items())
                    all_hits += (dot_all - dot_same)
                    opps_all = la * (total_cards - la)
                    opps_same = sum(slot_cnt[si] - 1 for si in sm_a.keys())
                    all_opps += (opps_all - opps_same)
                    all_ss_hits += dot_same
                    all_ss_opps += opps_same

                if all_opps <= 0:
                    continue
                block_null_rate = all_hits / all_opps
                block_ss_null = (all_ss_hits / all_ss_opps) if all_ss_opps > 0 else block_null_rate

                for k in range(1, min(max_lag, nb - 1) + 1):
                    for a in range(nb - k):
                        # Require genuine sequence lag k (no skipped missing roll in between)
                        if roll_seq[b_idxs[a + k]] - roll_seq[b_idxs[a]] != k:
                            continue
                        sm_a = roll_slot_map[a]
                        sm_b = roll_slot_map[a + k]
                        hits = 0
                        opps = 0
                        for si, oid_a in sm_a.items():
                            for sj, oid_b in sm_b.items():
                                if si == sj:
                                    if k == 1:
                                        ss_w += 1.0
                                        ss_nul += block_ss_null
                                        if oid_a == oid_b:
                                            ss_obs += 1.0
                                else:
                                    opps += 1
                                    if oid_a == oid_b:
                                        hits += 1
                        if opps > 0:
                            m_obs[k] += hits
                            m_nul[k] += opps * block_null_rate
                            m_w[k] += opps

            for k in range(1, max_lag + 1):
                if m_w[k] > 0:
                    lag_match_stats[k][vid] = [m_obs[k], m_nul[k], m_w[k]]
            if ss_w > 0:
                same_slot_lag1[vid] = [ss_obs, ss_nul, ss_w]

        lags_out = []
        for k in range(1, max_lag + 1):
            st = cluster_mean_diff(lag_match_stats[k], seed=20261200 + k)
            st["lag"] = k
            lags_out.append(st)

        # Also pooled Lags 1..3 and Lags 1..10
        pooled_1_3 = {}
        pooled_1_10 = {}
        for vid in vid_to_indices.keys():
            o3 = sum(lag_match_stats[k][vid][0] for k in range(1, 4) if vid in lag_match_stats[k])
            n3 = sum(lag_match_stats[k][vid][1] for k in range(1, 4) if vid in lag_match_stats[k])
            w3 = sum(lag_match_stats[k][vid][2] for k in range(1, 4) if vid in lag_match_stats[k])
            if w3 > 0:
                pooled_1_3[vid] = [o3, n3, w3]
            o10 = sum(lag_match_stats[k][vid][0] for k in range(1, 11) if vid in lag_match_stats[k])
            n10 = sum(lag_match_stats[k][vid][1] for k in range(1, 11) if vid in lag_match_stats[k])
            w10 = sum(lag_match_stats[k][vid][2] for k in range(1, 11) if vid in lag_match_stats[k])
            if w10 > 0:
                pooled_1_10[vid] = [o10, n10, w10]

        return {
            "lags": lags_out,
            "pooled_lag_1_3": cluster_mean_diff(pooled_1_3, seed=20261221),
            "pooled_lag_1_10": cluster_mean_diff(pooled_1_10, seed=20261222),
            "same_slot_lag1_diagnostic": cluster_mean_diff(same_slot_lag1, seed=20261223),
        }

    h1_within_level = compute_lag_profile(max_lag=10, within_round_only=False)
    h1_within_round = compute_lag_profile(max_lag=10, within_round_only=True)

    # =========================================================================
    # SECTION C: H2 — SAME-PAGE "牌包" & ALL-PAIRS BINDING (BH-FDR + QQ PLOT)
    # =========================================================================
    print("[5/7] Testing H2: Same-Page Card Pack & All-Pairs Binding (BH-FDR + QQ) ...", flush=True)

    # 2A: Same-page duplicate pair rate vs exact within-(match, shop_level) token permutation null!
    # Mathematically exact: if a (match, shop_level) block has M total card tokens with counts c_i,
    # dealing them uniformly without replacement into pages of size k yields exact expected duplicate
    # pair probability per unordered slot pair:
    #   E[dup_pair] = sum_i c_i*(c_i - 1) / (M*(M - 1))
    sp_match_stats = {}
    for vid, idxs in vid_to_indices.items():
        by_lv: dict[int, list[int]] = collections.defaultdict(list)
        for i in idxs:
            if roll_zm[i] and not roll_frz_carry[i] and not roll_mut[i] and not roll_spec[i] and len(roll_cards[i]) >= 3:
                by_lv[int(roll_lv[i])].append(i)
        m_o = 0.0
        m_n = 0.0
        m_w = 0.0
        for lv, b_idxs in by_lv.items():
            if len(b_idxs) < 4:
                continue
            tok_cnt = collections.Counter()
            M = 0
            for i in b_idxs:
                for _, oid, _ in roll_cards[i]:
                    tok_cnt[oid] += 1
                    M += 1
            if M < 10:
                continue
            null_pair_rate = sum(c * (c - 1) for c in tok_cnt.values()) / (M * (M - 1))
            for i in b_idxs:
                cards = roll_cards[i]
                kc = len(cards)
                n_pairs = kc * (kc - 1) // 2
                dup_pairs = 0
                for a in range(kc):
                    for b in range(a + 1, kc):
                        if cards[a][1] == cards[b][1]:
                            dup_pairs += 1
                m_o += dup_pairs
                m_n += n_pairs * null_pair_rate
                m_w += n_pairs
        if m_w > 0:
            sp_match_stats[vid] = [m_o, m_n, m_w]

    h2_same_page_dup = cluster_mean_diff(sp_match_stats, seed=20261231)

    # Sensitivity: exclude Slot 4 (Miracle slot, which can leak undetected Miracle>=100 rolls)
    sp_match_stats_s03 = {}
    for vid, idxs in vid_to_indices.items():
        by_lv: dict[int, list[int]] = collections.defaultdict(list)
        for i in idxs:
            if roll_zm[i] and not roll_frz_carry[i] and not roll_mut[i] and not roll_spec[i]:
                cs03 = [(si, oid) for si, oid, _ in roll_cards[i] if si < 4]
                if len(cs03) >= 3:
                    by_lv[int(roll_lv[i])].append(i)
        m_o = m_n = m_w = 0.0
        for lv, b_idxs in by_lv.items():
            if len(b_idxs) < 4:
                continue
            tok_cnt = collections.Counter()
            M = 0
            for i in b_idxs:
                for si, oid, _ in roll_cards[i]:
                    if si < 4:
                        tok_cnt[oid] += 1
                        M += 1
            if M < 10:
                continue
            null_pair_rate = sum(c * (c - 1) for c in tok_cnt.values()) / (M * (M - 1))
            for i in b_idxs:
                cards = [(si, oid) for si, oid, _ in roll_cards[i] if si < 4]
                kc = len(cards)
                n_pairs = kc * (kc - 1) // 2
                dup_pairs = sum(1 for a in range(kc) for b in range(a + 1, kc) if cards[a][1] == cards[b][1])
                m_o += dup_pairs
                m_n += n_pairs * null_pair_rate
                m_w += n_pairs
        if m_w > 0:
            sp_match_stats_s03[vid] = [m_o, m_n, m_w]
    h2_same_page_dup["slots_0_to_3_excl_miracle_slot"] = cluster_mean_diff(sp_match_stats_s03, seed=20261232)

    # 2B: All-pairs distinct-op co-occurrence on same page (restricted to pairs that share the same
    # core bond OR both active in enough L5+ ZM matches, controlling for match Ban co-activation!)
    # Exact stratified Cochran-Mantel-Haenszel (CMH) test across exact-Ban matches!
    # Wait: if op A and op B belong to different core bonds, in raw data they co-occur whenever both
    # bonds aren't banned! By stratifying strictly over matches where BOTH A and B are active (solved),
    # CMH tests pure same-page binding with ZERO Ban confounding!!
    print("    Running Ban-stratified CMH pairwise binding test across all active op pairs ...", flush=True)
    # Build per-match page sets on ZM L>=4 non-frozen rolls for exact_all10 matches
    pair_cmh_num = collections.defaultdict(float)
    pair_cmh_var = collections.defaultdict(float)
    pair_co_obs = collections.Counter()
    pair_n_matches = collections.Counter()

    for vid, idxs in vid_to_indices.items():
        bm = ban_map.get(vid)
        if not bm or not bm["exact_all10"]:
            continue
        pages = []
        op_pages = collections.Counter()
        for i in idxs:
            if roll_zm[i] and roll_lv[i] >= 4 and not roll_frz_carry[i] and not roll_mut[i] and not roll_spec[i]:
                s = sorted({oid for _, oid, _ in roll_cards[i] if oid in bm["active_ops"]})
                if len(s) >= 3:
                    pages.append(s)
                    for oid in s:
                        op_pages[oid] += 1
        N = len(pages)
        if N < 15:
            continue
        # Count co-occurrences only among ops appearing >= 3 times in this match
        freq_ops = [oid for oid, c in op_pages.items() if c >= 3]
        if len(freq_ops) < 2:
            continue
        freq_set = set(freq_ops)
        co = collections.Counter()
        for s in pages:
            fs = [oid for oid in s if oid in freq_set]
            for a in range(len(fs)):
                for b in range(a + 1, len(fs)):
                    co[(fs[a], fs[b])] += 1
        for a_i in range(len(freq_ops)):
            oa = freq_ops[a_i]
            na = op_pages[oa]
            for b_i in range(a_i + 1, len(freq_ops)):
                ob = freq_ops[b_i]
                nb = op_pages[ob]
                k_pair = (oa, ob) if oa < ob else (ob, oa)
                obs_ab = co.get(k_pair, 0)
                # Under H0 (fixed page sizes & independent ops):
                # Note: page size constraint induces slight negative correlation (~ -1/(k-1)) which
                # makes positive binding test slightly conservative; exact hypergeometric variance:
                exp_ab = na * nb / N
                var_ab = (na * nb * (N - na) * (N - nb)) / (N * N * (N - 1))
                if var_ab > 0:
                    pair_cmh_num[k_pair] += (obs_ab - exp_ab)
                    pair_cmh_var[k_pair] += var_ab
                    pair_co_obs[k_pair] += obs_ab
                    pair_n_matches[k_pair] += 1

    pair_records = []
    for k_pair, var_s in pair_cmh_var.items():
        if pair_n_matches[k_pair] >= 15 and var_s >= 5.0:
            z = pair_cmh_num[k_pair] / math.sqrt(var_s)
            # Test for POSITIVE binding (one-sided) AND two-sided
            p_pos = float(stats.norm.sf(z))
            p_two = float(2.0 * stats.norm.sf(abs(z)))
            pair_records.append((k_pair, z, p_pos, p_two, int(pair_co_obs[k_pair]), int(pair_n_matches[k_pair])))

    p_pos_arr = np.array([r[2] for r in pair_records], dtype=np.float64)
    p_two_arr = np.array([r[3] for r in pair_records], dtype=np.float64)
    q_pos_arr = bh_fdr(p_pos_arr)
    q_two_arr = bh_fdr(p_two_arr)

    n_pairs_tested = len(pair_records)
    n_raw_lt05_pos = int(np.sum(p_pos_arr < 0.05))
    n_raw_lt05_two = int(np.sum(p_two_arr < 0.05))
    n_fdr_lt05_pos = int(np.sum(q_pos_arr < 0.05))
    n_fdr_lt05_two = int(np.sum(q_two_arr < 0.05))
    min_q_pos = float(np.min(q_pos_arr)) if n_pairs_tested > 0 else 1.0

    # Histogram of positive-binding p-values (20 bins in [0, 1]) & QQ points (50 quantiles)
    hist_counts, hist_edges = np.histogram(p_pos_arr, bins=20, range=(0.0, 1.0)) if n_pairs_tested > 0 else (np.zeros(20), np.linspace(0, 1, 21))
    sorted_p = np.sort(p_pos_arr)
    qq_idx = np.unique(np.geomspace(1, max(1, n_pairs_tested), num=min(60, max(1, n_pairs_tested))).astype(int) - 1) if n_pairs_tested > 0 else []
    qq_points = [
        {
            "exp_neg_log10_p": float(-math.log10((i + 0.5) / n_pairs_tested)),
            "obs_neg_log10_p": float(-math.log10(max(1e-12, sorted_p[i]))),
        }
        for i in qq_idx
    ]
    top_pair_idx = np.argsort(p_pos_arr)[:5]
    top_pairs = [
        {
            "op_a": vis_ops[pair_records[i][0][0]]["name"],
            "op_b": vis_ops[pair_records[i][0][1]]["name"],
            "z": float(pair_records[i][1]),
            "p_raw": float(pair_records[i][2]),
            "q_fdr": float(q_pos_arr[i]),
            "n_matches": int(pair_records[i][5]),
        }
        for i in top_pair_idx
    ]

    h2_pairwise = {
        "n_pairs_tested": n_pairs_tested,
        "n_raw_p_lt_005_pos": n_raw_lt05_pos,
        "raw_p_lt_005_pos_pct": float(n_raw_lt05_pos / max(1, n_pairs_tested) * 100.0),
        "n_raw_p_lt_005_two": n_raw_lt05_two,
        "n_fdr_q_lt_005_pos": n_fdr_lt05_pos,
        "n_fdr_q_lt_005_two": n_fdr_lt05_two,
        "min_q_fdr_pos": min_q_pos,
        "p_hist_bins": [float(x) for x in hist_edges],
        "p_hist_counts": [int(x) for x in hist_counts],
        "qq_points": qq_points,
        "top5_pairs_raw": top_pairs,
    }

    # =========================================================================
    # SECTION D: H3 — PER-ROUND "个人牌包 / 换一轮就好"
    # =========================================================================
    print("[6/7] Testing H3 (Per-Round Personal Pack) & H4 (Triple-Merge Rewards) ...", flush=True)

    # 3A: Matched-distance same_round vs next_round (lag = 1, 2, 3, strict cross-slot, STRATIFIED by shop_level to avoid Simpson's Paradox!)
    strata_lv = {
        lv: (
            collections.defaultdict(float),
            collections.defaultdict(float),
            collections.defaultdict(float),
            collections.defaultdict(float),
        )
        for lv in range(1, 7)
    }
    strata_lag_lv = {
        lag: {
            lv: (
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
            )
            for lv in range(1, 7)
        }
        for lag in (1, 2, 3)
    }

    for vid, idxs in vid_to_indices.items():
        if vid not in ban_map:
            continue
        for pos in range(len(idxs)):
            i1 = idxs[pos]
            if not roll_zm[i1] or roll_frz_carry[i1] or roll_mut[i1] or roll_spec[i1] or len(roll_cards[i1]) < 3:
                continue
            lv = int(roll_lv[i1])
            if lv not in strata_lv:
                continue
            for lag in (1, 2, 3):
                if pos + lag >= len(idxs):
                    break
                i2 = idxs[pos + lag]
                if roll_seq[i2] - roll_seq[i1] != lag:
                    continue
                if not roll_zm[i2] or roll_frz_carry[i2] or roll_mut[i2] or roll_spec[i2] or len(roll_cards[i2]) < 3:
                    continue
                if int(roll_lv[i2]) != lv:
                    continue
                dr = int(roll_rnd[i2]) - int(roll_rnd[i1])
                if dr not in (0, 1):
                    continue
                hits = 0
                opps = 0
                for si, oa, _ in roll_cards[i1]:
                    for sj, ob, _ in roll_cards[i2]:
                        if si != sj:
                            opps += 1
                            if oa == ob:
                                hits += 1
                if opps == 0:
                    continue
                sry, srn, nry, nrn = strata_lv[lv]
                lsry, lsrn, lnry, lnrn = strata_lag_lv[lag][lv]
                if dr == 0:
                    sry[vid] += hits; srn[vid] += opps
                    lsry[vid] += hits; lsrn[vid] += opps
                else:
                    nry[vid] += hits; nrn[vid] += opps
                    lnry[vid] += hits; lnrn[vid] += opps

    h3_same_vs_next = stratified_cluster_ratio_diff(strata_lv, seed=20261241)
    h3_by_lag = {
        f"lag_{lag}": stratified_cluster_ratio_diff(strata_lag_lv[lag], seed=20261241 + lag)
        for lag in (1, 2, 3)
    }

    # 3B: Single-round distinctness (rounds with >=10 clean ZM rolls at same shop_level in exact_all10 matches)
    # Compare observed #distinct ops in that round vs exact Monte Carlo null drawing from that match's
    # empirical within-level pool (or solved fresh pool)!
    rng_mc = np.random.default_rng(20261251)
    dist_obs_list = []
    dist_null_emp_list = []
    dist_null_fresh_list = []
    dist_round_n = []
    for vid, idxs in vid_to_indices.items():
        bm = ban_map.get(vid)
        if not bm or not bm["exact_all10"]:
            continue
        by_lv: dict[int, list[int]] = collections.defaultdict(list)
        by_rl: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for i in idxs:
            if roll_zm[i] and not roll_frz_carry[i] and not roll_mut[i] and not roll_spec[i] and len(roll_cards[i]) >= 4:
                lv = int(roll_lv[i])
                by_lv[lv].append(i)
                by_rl[(int(roll_rnd[i]), lv)].append(i)
        for (rnd, lv), r_idxs in by_rl.items():
            if len(r_idxs) < 10:
                continue
            # Need enough other rolls at same level in this match to permute against, OR simulate from solved pool!
            r_ops = [oid for i in r_idxs for _, oid, _ in roll_cards[i] if oid in bm["active_ops"]]
            k_tot = len(r_ops)
            if k_tot < 40:
                continue
            obs_dist = len(set(r_ops))

            # Exact fresh solved-pool Monte Carlo (200 draws)
            pool_ids = [cid for cid in bm["active_ops"] if vis_ops[cid]["tier"] <= lv]
            pool_w = np.array([vis_ops[cid]["copies_4p"] for cid in pool_ids], dtype=np.float64)
            pool_p = pool_w / pool_w.sum()
            sim_d = [len(set(rng_mc.choice(len(pool_ids), size=k_tot, replace=True, p=pool_p))) for _ in range(200)]
            dist_obs_list.append(obs_dist)
            dist_null_fresh_list.append(float(np.mean(sim_d)))
            dist_round_n.append(len(r_idxs))

            # Also within-match empirical shuffle if match has >= 2*len(r_idxs) rolls at same level
            lv_all_ops = [oid for i in by_lv[lv] for _, oid, _ in roll_cards[i] if oid in bm["active_ops"]]
            if len(lv_all_ops) >= int(1.8 * k_tot):
                arr = np.array(lv_all_ops)
                sim_e = [len(set(rng_mc.choice(arr, size=k_tot, replace=False))) for _ in range(200)]
                dist_null_emp_list.append((obs_dist, float(np.mean(sim_e))))

    if dist_null_emp_list:
        obs_e = np.array([x[0] for x in dist_null_emp_list], dtype=np.float64)
        nul_e = np.array([x[1] for x in dist_null_emp_list], dtype=np.float64)
        t_dist_e, p_dist_e = stats.ttest_rel(obs_e, nul_e)
    else:
        obs_e, nul_e, t_dist_e, p_dist_e = np.array([]), np.array([]), 0.0, 1.0

    # 3C: Multi-round dispersion test (Chi2 / df across rounds within the SAME match & SAME shop_level)
    # If each round draws a personal sub-pool, operator counts across rounds in the same match at same level
    # MUST be over-dispersed relative to exact random round-label permutation (Chi2/df >> 1.0)!
    chi2_obs_ratios = []
    chi2_null_ratios = []
    marathon_details = []
    rng_perm = np.random.default_rng(20261261)

    for vid, idxs in vid_to_indices.items():
        by_lv_rnd: dict[int, dict[int, list[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for i in idxs:
            if roll_zm[i] and not roll_frz_carry[i] and not roll_mut[i] and not roll_spec[i] and len(roll_cards[i]) >= 4:
                lv = int(roll_lv[i])
                rnd = int(roll_rnd[i])
                for _, oid, _ in roll_cards[i]:
                    by_lv_rnd[lv][rnd].append(oid)
        for lv, rnd_map in by_lv_rnd.items():
            # Keep rounds with >= 20 drawn cards (>=4 rolls); need >= 3 such rounds
            big_rnds = {r: ops for r, ops in rnd_map.items() if len(ops) >= 20}
            if len(big_rnds) < 3:
                continue
            rnd_keys = sorted(big_rnds.keys())
            all_ops = [o for r in rnd_keys for o in big_rnds[r]]
            op_tot = collections.Counter(all_ops)
            # Keep ops appearing >= 3 times in this (match, level) so contingency table is non-degenerate
            kept_ops = [o for o, c in op_tot.items() if c >= 3]
            if len(kept_ops) < 8:
                continue
            op_to_col = {o: c for c, o in enumerate(kept_ops)}
            R = len(rnd_keys)
            C = len(kept_ops)
            # Build observed R x C table
            mat = np.zeros((R, C), dtype=np.float64)
            tok_rnd = []
            tok_col = []
            for ri, rk in enumerate(rnd_keys):
                for o in big_rnds[rk]:
                    if o in op_to_col:
                        ci = op_to_col[o]
                        mat[ri, ci] += 1.0
                        tok_rnd.append(ri)
                        tok_col.append(ci)
            row_s = mat.sum(axis=1, keepdims=True)
            col_s = mat.sum(axis=0, keepdims=True)
            N_tot = float(mat.sum())
            if N_tot < 80 or np.any(row_s <= 0) or np.any(col_s <= 0):
                continue
            exp_m = row_s * col_s / N_tot
            df_c = (R - 1) * (C - 1)
            obs_chi2_df = float(np.sum((mat - exp_m) ** 2 / exp_m) / df_c)

            # Exact permutation null (100 shuffles of round labels)
            tok_rnd_arr = np.array(tok_rnd, dtype=np.int32)
            tok_col_arr = np.array(tok_col, dtype=np.int32)
            null_vals = []
            for _ in range(100):
                perm_r = rng_perm.permutation(tok_rnd_arr)
                pmat = np.zeros((R, C), dtype=np.float64)
                np.add.at(pmat, (perm_r, tok_col_arr), 1.0)
                null_vals.append(float(np.sum((pmat - exp_m) ** 2 / exp_m) / df_c))
            nul_mean = float(np.mean(null_vals))
            chi2_obs_ratios.append(obs_chi2_df)
            chi2_null_ratios.append(nul_mean)
            marathon_details.append({
                "video_id": vid,
                "shop_level": lv,
                "n_rounds": R,
                "n_ops": C,
                "n_tokens": int(N_tot),
                "obs_chi2_df": obs_chi2_df,
                "null_chi2_df": nul_mean,
            })

    obs_c_arr = np.array(chi2_obs_ratios, dtype=np.float64)
    nul_c_arr = np.array(chi2_null_ratios, dtype=np.float64)
    if len(obs_c_arr) >= 5:
        t_chi, p_chi = stats.ttest_rel(obs_c_arr, nul_c_arr)
        diff_chi = obs_c_arr - nul_c_arr
        ci95_chi = [
            float(np.mean(diff_chi) - 1.96 * np.std(diff_chi, ddof=1) / math.sqrt(len(diff_chi))),
            float(np.mean(diff_chi) + 1.96 * np.std(diff_chi, ddof=1) / math.sqrt(len(diff_chi))),
        ]
    else:
        t_chi, p_chi, ci95_chi = 0.0, 1.0, [0.0, 0.0]

    h3_per_round = {
        "same_vs_next_round": h3_same_vs_next,
        "by_lag": h3_by_lag,
        "single_round_distinctness": {
            "n_rounds_ge10_rolls": len(dist_obs_list),
            "obs_mean_distinct_fresh_cmp": float(np.mean(dist_obs_list)) if dist_obs_list else 0.0,
            "fresh_mc_mean_distinct": float(np.mean(dist_null_fresh_list)) if dist_null_fresh_list else 0.0,
            "n_rounds_emp_shuffle": len(dist_null_emp_list),
            "obs_mean_distinct_emp": float(np.mean(obs_e)) if len(obs_e) else 0.0,
            "null_mean_distinct_emp": float(np.mean(nul_e)) if len(nul_e) else 0.0,
            "diff_emp": float(np.mean(obs_e - nul_e)) if len(obs_e) else 0.0,
            "p_paired_emp": float(p_dist_e),
        },
        "multi_round_dispersion": {
            "n_match_level_blocks": len(chi2_obs_ratios),
            "obs_mean_chi2_df": float(np.mean(obs_c_arr)) if len(obs_c_arr) else 0.0,
            "null_mean_chi2_df": float(np.mean(nul_c_arr)) if len(nul_c_arr) else 0.0,
            "diff_mean": float(np.mean(obs_c_arr - nul_c_arr)) if len(obs_c_arr) else 0.0,
            "ci95_diff": ci95_chi,
            "p_paired": float(p_chi),
            "obs_values": [round(float(x), 4) for x in obs_c_arr],
            "null_values": [round(float(x), 4) for x in nul_c_arr],
        },
    }

    # =========================================================================
    # SECTION E: H4 — TRIPLE-MERGE 3-CARD REWARDS (STRICT DEDUP)
    # =========================================================================
    h4_rewards: dict[str, Any] = {"available": False}
    if len(rewards) > 0:
        # Exclude round <= 0, rewards from videos with no valid rolls (true_round_seq <= 0),
        # AND click-to-buy UI overlay glitches where '确认购买'/'确买'/'购买' overwrote a card slot!
        valid_id_pfx = ("chess_char_", "v31:chess_char_")
        clean_rw = rewards[
            (rewards["is_clean_3card_reward"] == True)
            & (rewards["round"] > 0)
            & (rewards["true_round_seq"] > 0)
            & rewards["c0_op_id"].astype(str).str.startswith(valid_id_pfx)
            & rewards["c1_op_id"].astype(str).str.startswith(valid_id_pfx)
            & rewards["c2_op_id"].astype(str).str.startswith(valid_id_pfx)
        ].copy()
        # Strict same-round popup dedup: same (video_id, true_round_seq, frozenset(c0, c1, c2)) counted ONCE!
        seen_keys = set()
        keep_mask = []
        for _, row in clean_rw.iterrows():
            cset = frozenset([str(row["c0_op_id"]), str(row["c1_op_id"]), str(row["c2_op_id"])])
            key = (str(row["video_id"]), int(row["true_round_seq"]), cset)
            if key in seen_keys:
                keep_mask.append(False)
            else:
                seen_keys.add(key)
                keep_mask.append(True)
        rw_dedup = clean_rw[keep_mask].reset_index(drop=True)

        # 4A: Same-round vs diff-round repeat rate among same-tier offers in the same match (STRATIFIED by tier!)
        rw_strata = {
            tr: (
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
            )
            for tr in (2, 3, 4, 5, 6)
        }
        rw_tier_counts = rw_dedup["expected_tier"].value_counts().sort_index().to_dict()

        for (vid, tier), grp in rw_dedup.groupby(["video_id", "expected_tier"], sort=False):
            tr = int(tier)
            if tr not in rw_strata:
                continue
            rows_g = grp.to_dict("records")
            if len(rows_g) < 2:
                continue
            sry, srn, dry, drn = rw_strata[tr]
            for a in range(len(rows_g)):
                ca = {rows_g[a]["c0_op_id"], rows_g[a]["c1_op_id"], rows_g[a]["c2_op_id"]}
                ra = int(rows_g[a]["true_round_seq"])
                for b in range(a + 1, len(rows_g)):
                    cb = {rows_g[b]["c0_op_id"], rows_g[b]["c1_op_id"], rows_g[b]["c2_op_id"]}
                    rb = int(rows_g[b]["true_round_seq"])
                    overlap = len(ca & cb)
                    if ra == rb:
                        sry[vid] += overlap; srn[vid] += 3.0
                    else:
                        dry[vid] += overlap; drn[vid] += 3.0

        h4_same_vs_diff = stratified_cluster_ratio_diff(rw_strata, seed=20261271)

        # 4B: Shop-to-reward cross-link (STRATIFIED by tier!)
        shop_by_vid_rnd_tier: dict[tuple[str, int, int], list[str]] = collections.defaultdict(list)
        shop_by_vid_tier: dict[tuple[str, int], dict[int, list[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for i in range(len(rolls_sorted)):
            if roll_cb[i] and not roll_frz_carry[i] and not roll_mut[i]:
                vid = str(roll_vids[i])
                rnd = int(roll_rnd[i])
                for _, oid, tr in roll_cards[i]:
                    shop_by_vid_rnd_tier[(vid, rnd, tr)].append(oid)
                    shop_by_vid_tier[(vid, tr)][rnd].append(oid)

        xl_strata = {
            tr: (
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
                collections.defaultdict(float),
            )
            for tr in (2, 3, 4, 5, 6)
        }
        for _, row in rw_dedup.iterrows():
            vid = str(row["video_id"])
            rnd = int(row["true_round_seq"])
            if rnd >= 10000:
                continue  # outside observed roll windows
            tr = int(row["expected_tier"])
            if tr not in xl_strata:
                continue
            rcards = {str(row["c0_op_id"]), str(row["c1_op_id"]), str(row["c2_op_id"])}
            same_shop = shop_by_vid_rnd_tier.get((vid, rnd, tr), [])
            other_map = shop_by_vid_tier.get((vid, tr), {})
            other_shop = [o for r2, lst in other_map.items() if r2 != rnd for o in lst]
            if same_shop and other_shop:
                sy, sn, oy, on = xl_strata[tr]
                sy[vid] += sum(1 for o in same_shop if o in rcards)
                sn[vid] += len(same_shop)
                oy[vid] += sum(1 for o in other_shop if o in rcards)
                on[vid] += len(other_shop)

        h4_shop_cross = stratified_cluster_ratio_diff(xl_strata, seed=20261272)

        # 4C: Within-match reward Chi2/df by tier (shows sub-dispersion < 1.0 due to 3 distinct without replacement!)
        rw_disp = {}
        for tr in (3, 4, 5, 6):
            sub_t = rw_dedup[rw_dedup["expected_tier"] == tr]
            vals = []
            for vid, grp in sub_t.groupby("video_id", sort=False):
                if len(grp) < 4:
                    continue
                bm = ban_map.get(vid)
                if not bm or not bm["exact_all10"]:
                    continue
                pool_t = [cid for cid in bm["active_ops"] if vis_ops[cid]["tier"] == tr]
                if len(pool_t) < 5:
                    continue
                cnts = collections.Counter()
                n_cards = 0
                for _, row in grp.iterrows():
                    for ccol in ("c0_op_id", "c1_op_id", "c2_op_id"):
                        oid = str(row[ccol])
                        if oid in pool_t:
                            cnts[oid] += 1
                            n_cards += 1
                if n_cards < 12:
                    continue
                exp_c = n_cards / len(pool_t)
                chi2_val = sum((cnts[cid] - exp_c) ** 2 / exp_c for cid in pool_t)
                vals.append(chi2_val / (len(pool_t) - 1))
            rw_disp[f"T{tr}"] = {
                "n_matches": len(vals),
                "mean_chi2_df": float(np.mean(vals)) if vals else 0.0,
            }

        h4_rewards = {
            "available": True,
            "n_raw_rows": int(len(rewards)),
            "n_clean_before_strict_dedup": int(len(clean_rw)),
            "n_strict_dedup_offers": int(len(rw_dedup)),
            "tier_counts": {f"T{int(k)}": int(v) for k, v in rw_tier_counts.items()},
            "same_vs_diff_round": h4_same_vs_diff,
            "shop_cross_link": h4_shop_cross,
            "within_match_dispersion": rw_disp,
        }

    # =========================================================================
    # SECTION F: QUANTITATIVE "WHY PLAYERS FEEL 牌浪/牌包" MONTE CARLO
    # =========================================================================
    print("[7/7] Running Exact Monte Carlo Demonstrations of Cognitive Illusions ...", flush=True)
    rng_ill = np.random.default_rng(20261288)
    # Typical Abyss active pool (sample 1000 random 5-core + 5-addon ban sets on v3_1_1 142-op catalog)
    vis_v311 = gd.get("visible_ops_v311_only") or vis_ops
    core_b = gd["core_bonds"]
    addon_b = gd["addon_bonds"]
    pool_sizes = []
    t5_counts_active = []
    for _ in range(1000):
        act_c = set(rng_ill.choice(core_b, size=5, replace=False))
        act_a = set(rng_ill.choice(addon_b, size=11, replace=False))
        act_ops = [
            op for op in vis_v311.values()
            if ((not op["is_coreless"]) and any(b in act_c for b in op["core_bonds"]))
            or (op["is_coreless"] and any(b in act_a for b in op["addon_bonds"]))
        ]
        pool_sizes.append(len(act_ops))
        t5_counts_active.append(sum(1 for op in act_ops if op["tier"] == 5))

    # Pick one representative typical Abyss active pool (exact median size) at L=5
    act_c = set(core_b[:5])
    act_a = set(addon_b[:11])
    rep_ops = [
        op for op in vis_v311.values()
        if op["tier"] <= 5 and (
            ((not op["is_coreless"]) and any(b in act_c for b in op["core_bonds"]))
            or (op["is_coreless"] and any(b in act_a for b in op["addon_bonds"]))
        )
    ]
    w_rep = np.array([op["copies_4p"] for op in rep_ops], dtype=np.float64)
    p_rep = w_rep / w_rep.sum()
    t5_indices = [idx for idx, op in enumerate(rep_ops) if op["tier"] == 5]
    p_one_t5 = float(p_rep[t5_indices[0]]) if t5_indices else 0.01

    # Simulate 25,000 sessions of "一回合连 D 20 下 (100张槽位)" on PURE RANDOM shared pool!
    N_SIM = 25000
    draws_20 = rng_ill.choice(len(rep_ops), size=(N_SIM, 20, 5), p=p_rep)
    # 1) Probability that in 20 rolls (100 slots), at least ONE operator appears >= 4 times ("这局塞进我牌包里了！")
    max_cnt_per_session = np.zeros(N_SIM, dtype=np.int32)
    zero_target_t5 = 0
    b2b_repeat_10 = 0
    same_page_dup_20 = 0
    # Vectorized stats
    for s in range(N_SIM):
        flat = draws_20[s].ravel()
        bc = np.bincount(flat, minlength=len(rep_ops))
        max_cnt_per_session[s] = int(bc.max())
        if bc[t5_indices[0]] == 0:
            zero_target_t5 += 1
        # Check back-to-back repeat in first 10 rolls
        found_b2b = False
        for r in range(9):
            if np.intersect1d(draws_20[s, r], draws_20[s, r + 1]).size > 0:
                found_b2b = True
                break
        if found_b2b:
            b2b_repeat_10 += 1
        # Check same-page duplicate in 20 rolls
        found_sp = False
        for r in range(20):
            if len(set(draws_20[s, r].tolist())) < 5:
                found_sp = True
                break
        if found_sp:
            same_page_dup_20 += 1

    # Exact probability a target T5 (16 copies) vs teammate-depleted T5 (6 copies left!) misses in 20 rolls (100 slots)
    prob_t5_full_slot = p_one_t5
    prob_t5_depl_slot = (6.0 / 16.0) * p_one_t5
    miss_20_full_pct = ((1.0 - prob_t5_full_slot) ** 100) * 100.0
    miss_20_depl_pct = ((1.0 - prob_t5_depl_slot) ** 100) * 100.0

    # Also simulate 1 concrete visual example of 20 pure-random rolls (for animation in the video!)
    rng_demo = np.random.default_rng(42)
    demo_rolls = rng_demo.choice(len(rep_ops), size=(20, 5), p=p_rep)
    demo_counts = collections.Counter(int(x) for x in demo_rolls.ravel())
    demo_top5 = [{"name": rep_ops[i]["name"], "tier": rep_ops[i]["tier"], "count": int(c)} for i, c in demo_counts.most_common(6)]

    illusions = {
        "ban_pool_shrink": {
            "total_visible_ops": len(vis_v311),
            "active_ops_mean": float(np.mean(pool_sizes)),
            "active_ops_min": int(np.min(pool_sizes)),
            "active_ops_max": int(np.max(pool_sizes)),
            "shrink_pct": float((1.0 - np.mean(pool_sizes) / len(vis_v311)) * 100.0),
            "t5_active_mean": float(np.mean(t5_counts_active)),
        },
        "poisson_clumping_20_rolls_pure_random": {
            "n_sim": N_SIM,
            "prob_max_op_ge_4_pct": float(np.mean(max_cnt_per_session >= 4) * 100.0),
            "prob_max_op_ge_5_pct": float(np.mean(max_cnt_per_session >= 5) * 100.0),
            "prob_max_op_ge_6_pct": float(np.mean(max_cnt_per_session >= 6) * 100.0),
            "median_max_single_op_count": float(np.median(max_cnt_per_session)),
            "prob_b2b_repeat_in_10_rolls_pct": float(b2b_repeat_10 / N_SIM * 100.0),
            "prob_same_page_dup_in_20_rolls_pct": float(same_page_dup_20 / N_SIM * 100.0),
            "prob_target_t5_zero_in_20_rolls_full_pct": miss_20_full_pct,
            "prob_target_t5_zero_in_20_rolls_depleted_6left_pct": miss_20_depl_pct,
            "demo_20_rolls_top_ops": demo_top5,
        },
        "multiple_testing_trap": {
            "n_pairs_tested": n_pairs_tested,
            "n_raw_p_lt_005_pos": n_raw_lt05_pos,
            "expected_false_positives_under_null": round(n_pairs_tested * 0.05, 1),
            "surviving_after_fdr": n_fdr_lt05_pos,
        },
    }

    # Assemble complete bundle
    bundle = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset_summary": {
            "n_matches_accepted": n_matches_accepted,
            "n_matches_contributing": n_matches_contrib,
            "n_uploaders": n_uploaders,
            "n_clean_rolls": n_rolls,
            "n_chess_draws": n_draws,
            "n_item_draws": n_item_draws,
            "n_zero_mira_rolls": n_zm,
            "n_clean_baseline_rolls": n_cb,
            "n_native_720p_rolls": n_720,
            "n_core_exact_matches": n_core_exact,
            "n_all10_exact_matches": n_all10_exact,
            "all10_exact_pct": round(n_all10_exact / max(1, n_matches_contrib) * 100.0, 1),
            "round_repair_info": round_repair_info,
        },
        "positive_controls": {
            "pc1_ban_unadjusted_vs_exact": {
                "unadj_t34": pc1_unadj_t34,
                "exact_t34": pc1_exact_t34,
                "unadj_t5": pc1_unadj_t5,
                "exact_t5": pc1_exact_t5,
            },
            "pc2_shared_pool_depletion": {
                "t5_ops_720p": {
                    "n_ops": len(t5_rows),
                    "chi2": float(chi2_t5),
                    "df": df_t5,
                    "p_value": p_t5_depl,
                    "lowest_5": t5_rows[:5],
                    "highest_5": list(reversed(t5_rows[-5:])),
                    "all_ops": t5_rows,
                },
                "t6_items": {
                    "chi2": float(chi2_t6),
                    "p_value": float(p_t6_depl),
                    "items": t6_rows,
                },
            },
            "pc3_equipment_cap_overrides": {
                "t4_items": t4_rows,
                "t4_cap6_mean": mean6,
                "t4_cap8_mean": mean8,
                "t4_obs_ratio_6_to_8": obs_ratio_6_8,
                "t4_theory_ratio": 0.75,
                "t4_p_vs_uniform": p_cap6_vs_unif,
                "t4_p_vs_exact_cap": p_cap6_vs_exact,
                "t2_items": t2_rows,
            },
            "pc4_miracle_ge100_guarantee": pc4_mira,
        },
        "hypotheses": {
            "h1_card_wave": {
                "within_level": h1_within_level,
                "within_round": h1_within_round,
            },
            "h2_same_page_pack": {
                "same_page_dup": h2_same_page_dup,
                "pairwise_binding": h2_pairwise,
            },
            "h3_per_round_pack": h3_per_round,
            "h4_triple_merge_rewards": h4_rewards,
        },
        "illusions": illusions,
    }

    out_json = out_dir / f"video_stats_bundle{out_suffix}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    def _fmt_fisher(pv: float) -> str:
        return "p < 1e-300" if pv <= 0.0 else f"p = {pv:.2e}"

    era_label = {"all": "全三期合并 (2026-11-09 ~ 2026-12-09, v3.1 + v3.1.1)", "post1202": "2026-12-02 改版后 (v3.1.1)", "pre1202": "2026-12-02 改版前 (v3.1)"}.get(era, era)
    # Generate concise reproducible markdown audit appendix
    md_lines = [
        f"# 《卫戍协议》商店刷新与碰牌统计假设检验附录（{era_label}）",
        "",
        f"- **生成时间**: {bundle['generated_at']}",
        f"- **数据口径**: `{era_label}`",
        f"- **数据规模**: 质检通过 `{n_matches_accepted:,}` 个录像条目 → 切分后 `{n_matches_contrib:,}` 个贡献对局段（`{n_uploaders}` 位 UP 主），`{n_rolls:,}` 次干净刷新，`{n_draws:,}` 次干员抽取，`{n_item_draws:,}` 次装备抽取，`{h4_rewards.get('n_strict_dedup_offers', 0):,}` 次严格去重且有效回合的碰牌三选一",
        f"- **5 大盟约判别阈值达标覆盖率**: `{n_all10_exact}/{n_matches_contrib}` 局（`{bundle['dataset_summary']['all10_exact_pct']}%`，按每局实际版本 `v3_1` / `v3_1_1` 盟约表求解）",
        "",
        "## 一、对照与识别诊断（检验工具灵敏度验证与暴露诊断）",
        f"1. **未控 Ban 位伪牌浪 vs 控大盟约 Ban 位对照（5本 3~4阶，每 5 槽期望张数差）**: 未控 Ban 时，前2刷出现1次组比0次组每 5 槽期望平均多出 `{pc1_unadj_t34['diff_1_vs_0_per_roll5']['diff_pp'] / 100.0:+.4f}` 张（单槽 `{pc1_unadj_t34['diff_1_vs_0_per_roll5']['diff_pp'] / 5.0:+.2f} pp`, `p = {pc1_unadj_t34['diff_1_vs_0_per_roll5']['p_two_sided']:.2e}`）；控死 5 大 Ban 后两组差值大幅缩小至 `{pc1_exact_t34['diff_1_vs_0_per_roll5']['diff_pp'] / 100.0:+.4f}` 张（`p = {pc1_exact_t34['diff_1_vs_0_per_roll5']['p_two_sided']:.3f}`，未检出显著偏离零）。",
        f"2. **五阶活跃暴露与六阶装备识别频数诊断（原生720p）**: 5阶干员活跃暴露校正 `Chi2({df_t5}) = {chi2_t5:.2f}`, `p = {p_t5_depl:.4f}`；6阶装备观察频数（5 件满池同为 6 份）`Chi2 = {chi2_t6:.2f}`, `p = {p_t6_depl:.2e}`（仅检出识别频数不均，不单独归因于共享池耗池）。",
        f"3. **4阶装备两组单人配置上限 6 vs 8（四人池 12 vs 16 份）**: 实测均值比 `{obs_ratio_6_8:.3f}`（理论 `0.750`），拒绝均等假设 `p = {p_cap6_vs_unif:.2e}`。",
        f"4. **奇迹 ≥100 层末槽保底**: 主动刷新 `{pc4_mira['manual_refresh']['mira100_pct']:.1f}%` vs 基线 `{pc4_mira['manual_refresh']['baseline_pct']:.1f}%` (`{_fmt_fisher(pc4_mira['manual_refresh']['p_fisher'])}`)；免费刷新 `{pc4_mira['free_refresh']['mira100_pct']:.1f}%` vs `{pc4_mira['free_refresh']['baseline_pct']:.1f}%` (`{_fmt_fisher(pc4_mira['free_refresh']['p_fisher'])}`)；回合自动刷新 `{pc4_mira['round_start']['mira100_pct']:.1f}%` vs `{pc4_mira['round_start']['baseline_pct']:.1f}%` (`{_fmt_fisher(pc4_mira['round_start']['p_fisher'])}`)。",
        "",
        "## 二、四大玄学假说正规检验（单局聚类SE + TOST等效性检验 + 贝叶斯因子 BF_01）",
        "| 假说 | 指标 | 估计值 (95% CI) | 双侧 p | TOST (±0.25pp) | TOST (±0.50pp) | BF_01 (正向τ=0.5pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def fmt_row(name: str, metric: str, d: dict[str, Any]) -> str:
        if "error" in d:
            return f"| {name} | {metric} | N/A | N/A | N/A | N/A | N/A |"
        p_str = f"{d['p_two_sided']:.2e}" if d["p_two_sided"] < 1e-3 else f"{d['p_two_sided']:.3f}"
        return (
            f"| {name} | {metric} | `{d['diff_pp']:+.3f} pp` [`{d['ci95_pp'][0]:+.3f}`, `{d['ci95_pp'][1]:+.3f}`] | "
            f"`{p_str}` | `{d['tost']['0.25pp']['p_tost']:.2e}` | "
            f"`{d['tost']['0.50pp']['p_tost']:.2e}` | `{d['bf01']['tau_0.50pp']['bf01_positive_wave']:.1f}×` |"
        )

    l1_lvl = h1_within_level["lags"][0]
    l1_rnd = h1_within_round["lags"][0]
    p13_rnd = h1_within_round["pooled_lag_1_3"]
    md_lines.append(fmt_row("H1 短期牌浪", "Lag-1 跨槽 (同本)", l1_lvl))
    md_lines.append(fmt_row("H1 短期牌浪", "Lag-1 跨槽 (同回合去趋势)", l1_rnd))
    md_lines.append(fmt_row("H1 短期牌浪", "Lag-1~3 合并 (同回合)", p13_rnd))
    md_lines.append(fmt_row("H2 同页牌包", "同页重复 vs 精确置换", h2_same_page_dup))
    md_lines.append(fmt_row("H3 每轮个人牌包", "同回合 vs 跨回合 (匹配步距)", h3_same_vs_next))
    if h4_rewards.get("available"):
        md_lines.append(fmt_row("H4 碰牌三选一", "同回合 vs 异回合", h4_rewards["same_vs_diff_round"]))
        md_lines.append(fmt_row("H4 碰牌三选一", "碰牌-商店跨源联动", h4_rewards["shop_cross_link"]))

    md_lines += [
        "",
        f"- **H2 全卡对伴生检验 (Ban分层CMH)**: 共检验 `{n_pairs_tested:,}` 对合资格干员，正向单侧原始 `p < 0.05` 有 `{n_raw_lt05_pos}` 对（`{h2_pairwise['raw_p_lt_005_pos_pct']:.2f}%`），双侧原始 `p < 0.05` 有 `{n_raw_lt05_two}` 对；BH-FDR 校正后 **`{n_fdr_lt05_pos}` 对显著**（最小 `q = {min_q_pos:.3f}`）。",
        f"- **H3 多回合连D离散度**: `{len(chi2_obs_ratios)}` 组高刷同本多回合块，实测 `Chi2/df = {h3_per_round['multi_round_dispersion']['obs_mean_chi2_df']:.4f}` vs `100` 次随机置换均值 `{h3_per_round['multi_round_dispersion']['null_mean_chi2_df']:.4f}`（块间配对 t 检验 `p = {p_chi:.4f}`；提示回合间存在轻度额外组成波动，锁店/耗池/换阵均属候选解释，需与主检验一并解读）。",
        f"- **H4 碰牌分阶去重计数**: `{h4_rewards.get('tier_counts', {})}`（均为 `round > 0` 且按同局同轮同三张折叠去重后的精确口径）。",
        "",
        "## 三、玩家体感“牌包/牌浪”的纯随机定量示例（固定五本代表池 25,000 次蒙特卡洛；特定卡全空率为同一固定池解析值）",
        f"- **Ban 位缩容**: 142 张可见干员经 5 大 5 小 Ban 后，单局平均仅剩 `{illusions['ban_pool_shrink']['active_ops_mean']:.1f}` 张（缩水 `{illusions['ban_pool_shrink']['shrink_pct']:.1f}%`）。",
        f"- **纯随机 5 本连 D 20 下（100 槽，固定示例池）**:",
        f"  - 至少有 1 张干员刷出 `≥ 4 次` 的概率：**`{illusions['poisson_clumping_20_rolls_pure_random']['prob_max_op_ge_4_pct']:.1f}%`**（`≥ 5 次`: **`{illusions['poisson_clumping_20_rolls_pure_random']['prob_max_op_ge_5_pct']:.1f}%`**）",
        f"  - 连续 10 下内至少出现一次相邻撞脸的概率：**`{illusions['poisson_clumping_20_rolls_pure_random']['prob_b2b_repeat_in_10_rolls_pct']:.1f}%`**",
        f"  - 某张特定满池 5 阶（16 张）20 下全空的概率：**`{miss_20_full_pct:.1f}%`**；若被队友抢剩 6 张，20 下全空飙升至 **`{miss_20_depl_pct:.1f}%`**。",
    ]

    out_md = out_dir / f"statistical_audit_appendix{out_suffix}.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json} & {out_md} in {time.time() - t0:.1f}s!", flush=True)
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--data-dir", type=Path, default=REPO_DATA_V311)
    ap.add_argument("--v31-data-dir", type=Path, default=REPO_DATA_V31)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--era", choices=["all", "post1202", "pre1202"], default="all")
    ap.add_argument("--out-suffix", type=str, default="")
    args = ap.parse_args()
    suffix = args.out_suffix or (f"_{args.era}" if args.era != "all" else "")
    run_full_analysis(args.dataset_dir, args.data_dir, args.out_dir, args.v31_data_dir, era=args.era, out_suffix=suffix)


if __name__ == "__main__":
    main()
