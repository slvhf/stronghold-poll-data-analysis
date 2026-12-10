#!/usr/bin/env python3
"""
Dual-era (ALL vs Post-12.2 v3_1_1_post1202) V5 supplementary metrics:
  1) 1..20 cumulative distinct-operator curve (real consecutive vs shuffled order)
  2) Exact 5-slot same-page multiplicity (raw vs verified ordinary excluding proven [NO INFO] Wx5 & HR-record)
     + within-page vs same-round cross-slot pair match ratio (tests without-replacement within single page!)
  3) Exact within-(vid, rnd, lv) matched Early R1-R5 / Mid R6-R10 / Late R11-R15 / Short-Round 3-5D / Long-Round >=10D Lag-1
  4) PRNG tier-reversal check (Zero-Miracle L5->T5 & L6->T6)
  5) Official L1..L6 tier probability alignment (copyWeighted theory vs Zero-Miracle empirical)
  6) 5-slot marginal uniformity (Zero-Miracle L5 T5 & L6 T6)
  7) Card-pack sub-model checks including "per-round exclude k=1..40 ops" & per-tier T1..T6 same-round vs next-round conditional return!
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

VP = Path(r"scripts/analysis")
DS = VP.parent / "dataset_mega_v3"
DATA_DIR = Path(r"data/game_spec\act3autochess-v3_1_1")
sys.path.insert(0, str(VP))
import hypothesis_tests_video as htv

# Visually audited non-ordinary >=4-same pages from raw video frame inspection on remote_worker:
# - BV1DgkdzwEy4_p05 (W x 5): 5 empty "[ NO INFO ]" sold-out slots misclassified as W
# - BV13XWL6xEuf_p05 (Miss.Christine x 4), BV1mEsy6NE5U (夜莺 x 4), BV1pFsE6pE1u (历阵锐枪芬/凯瑟琳 x 4): verified 人事部记录 special refresh
# - BV1dxk4ztEjv (淬羽赫默 x 5): special refresh on single-bond 助力 pool
AUDITED_NON_ORDINARY_KEYS = {
    ("BV1DgkdzwEy4_p05#m02", 2, 4),
    ("BV1DgkdzwEy4_p05#m03", 8, 4),
    ("BV13XWL6xEuf_p05", 14, 5),
    ("BV1mEsy6NE5U", 15, 5),
    ("BV1pFsE6pE1u", 14, 6),
    ("BV1dxk4ztEjv", 9, 4),
}


def exact_probs_no_rep(counts):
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


def run_era(label: str, r_in: pd.DataFrame, gd: dict, theo_tier: dict, theo_mult_norep: dict) -> dict:
    vis_ops = gd["visible_ops"]
    r = r_in.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

    slot_ops = [r[f"slot{i}_op_id"].to_numpy() for i in range(5)]
    slot_cfs = [r[f"slot{i}_conf"].to_numpy() for i in range(5)]
    frz_masks = [htv.parse_bool_mask(x) for x in r["slot_frozen_mask"]]
    rk = r["k_slots"].to_numpy()
    rvids = r["video_id"].to_numpy()
    rseq = r["refresh_seq_in_match"].to_numpy()
    rrnd = r["round"].to_numpy()
    rlv = r["shop_level"].to_numpy()
    rcb = r["is_clean_baseline_roll"].to_numpy(dtype=bool)
    rzm = r["is_zero_mira_strict_roll"].to_numpy(dtype=bool)
    rspec = r["is_special_refresh_suspected"].to_numpy(dtype=bool)
    rmut = r["is_single_slot_mutate"].to_numpy(dtype=bool) | r["is_item_only_mutate"].to_numpy(dtype=bool)
    rfrz = r["frozen_carryover"].to_numpy(dtype=bool)

    rcards = []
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

    by_vid = collections.defaultdict(list)
    for i, v in enumerate(rvids):
        by_vid[str(v)].append(i)

    # ------------------------------------------------------------------
    # 1. 1..20 Cumulative Distinct-Operator Curve (matching compute_near20_curve.py: L3..L6 >=20 clean seqs)
    # ------------------------------------------------------------------
    seqs = []
    for (v, lv), grp in r.groupby(["video_id", "shop_level"], sort=False):
        if int(lv) < 3 or int(lv) > 6:
            continue
        cur_seq = []
        prev_map = None
        for i in grp.index.to_numpy():
            if not rcb[i] or rspec[i] or rmut[i] or rfrz[i]:
                continue
            pmap = {s: o for s, o, _ in rcards[i]}
            if len(pmap) < 3:
                continue
            if prev_map is not None:
                same_pos = sum(1 for s, o in pmap.items() if prev_map.get(s) == o)
                if same_pos >= 2:
                    continue
            prev_map = pmap
            cur_seq.append(rcards[i])
        if len(cur_seq) >= 20:
            seqs.append((str(v), int(lv), cur_seq))

    rng = np.random.default_rng(20261210)
    obs_mat = np.zeros((len(seqs), 20), dtype=np.float64)
    null_mat = np.zeros((len(seqs), 20), dtype=np.float64)
    for si, (_, _, seq) in enumerate(seqs):
        n_s = len(seq)
        sets = [frozenset(o for _, o, _ in roll) for roll in seq]
        # Average over all contiguous windows of length 20 (stride 5)
        starts = list(range(0, n_s - 20 + 1, 5))
        acc_o = np.zeros(20, dtype=np.float64)
        for st in starts:
            seen = set()
            for k in range(20):
                seen |= sets[st + k]
                acc_o[k] += len(seen)
        obs_mat[si] = acc_o / len(starts)

        acc_n = np.zeros(20, dtype=np.float64)
        N_P = 120
        for _ in range(N_P):
            perm = rng.choice(n_s, size=20, replace=False)
            seen = set()
            for k in range(20):
                seen |= sets[perm[k]]
                acc_n[k] += len(seen)
        null_mat[si] = acc_n / N_P

    near20_pts = []
    for k in range(20):
        d = obs_mat[:, k] - null_mat[:, k] if len(seqs) > 0 else np.array([0.0])
        mn_o = float(obs_mat[:, k].mean()) if len(seqs) > 0 else 0.0
        mn_n = float(null_mat[:, k].mean()) if len(seqs) > 0 else 0.0
        diff = float(d.mean())
        se = float(d.std(ddof=1) / math.sqrt(max(1, len(d)))) if len(seqs) > 1 else 0.0
        p = float(2.0 * stats.t.sf(abs(diff / se), df=max(1, len(d) - 1))) if se > 0 else 1.0
        near20_pts.append({
            "k": k + 1,
            "obs": round(mn_o, 4),
            "null": round(mn_n, 4),
            "diff": round(diff, 4),
            "se": round(se, 4),
            "p": round(p, 4),
        })

    # ------------------------------------------------------------------
    # 2. 5-slot Same-Page Multiplicity + Within-Page vs Same-Round Cross-Slot
    # ------------------------------------------------------------------
    hist_raw = collections.Counter()
    hist_verified = collections.Counter()
    lv_cnt_ver = collections.Counter()
    by_vrl = collections.defaultdict(list)
    n_excluded_audited = 0
    for i in range(len(r)):
        if not rcb[i] or rspec[i] or rmut[i] or rfrz[i]:
            continue
        if len(rcards[i]) != 5:
            continue
        ops = [o for _, o, _ in rcards[i]]
        mx = max(collections.Counter(ops).values())
        hist_raw[mx] += 1
        key = (str(rvids[i]), int(rrnd[i]), int(rlv[i]))
        if mx >= 4 and key in AUDITED_NON_ORDINARY_KEYS:
            n_excluded_audited += 1
            continue
        hist_verified[mx] += 1
        lv = int(rlv[i])
        lv_cnt_ver[lv] += 1
        by_vrl[(str(rvids[i]), int(rrnd[i]), lv)].append(ops)

    # Full untouched 4P pool expectation matched to lv_cnt_ver
    n_ver = sum(hist_verified.values())
    theo_exp_untouched = sum(theo_mult_norep[lv] * lv_cnt_ver[lv] for lv in [4, 5, 6])

    # Within-page vs Same-round Cross-slot pair match rate (groups >=2 pages)
    w_hits = w_opps = cs_exp = 0.0
    m_wh = collections.defaultdict(float)
    m_wo = collections.defaultdict(float)
    m_ch = collections.defaultdict(float)
    m_co = collections.defaultdict(float)
    n_pg_paired = 0
    for (v, rn, lv), pgs in by_vrl.items():
        if lv not in (4, 5, 6) or len(pgs) < 2:
            continue
        m = len(pgs)
        n_pg_paired += m
        wh = 0
        for ops in pgs:
            c = collections.Counter(ops)
            for cnt in c.values():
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

    within_vs_cs = htv.cluster_ratio_diff(m_wh, m_wo, m_ch, m_co, n_boot=500, seed=20261211)

    same_page_block = {
        "n_pages_raw": int(sum(hist_raw.values())),
        "n_excluded_audited_special_or_cv": int(n_excluded_audited),
        "n_pages_verified": int(n_ver),
        "hist_raw": {str(k): int(hist_raw[k]) for k in range(1, 6)},
        "hist_verified": {str(k): int(hist_verified[k]) for k in range(1, 6)},
        "pct_verified": {str(k): round(hist_verified[k] / max(1, n_ver) * 100.0, 4) for k in range(1, 6)},
        "untouched_4p_norep_theory_expected_n": {str(k): round(float(theo_exp_untouched[k - 1]), 5) for k in range(1, 6)},
        "untouched_4p_norep_theory_pct": {str(k): round(float(theo_exp_untouched[k - 1] / max(1, n_ver) * 100.0), 6) for k in range(1, 6)},
        "within_page_vs_samernd_crossslot": {
            "n_pages": int(n_pg_paired),
            "within_page_pair_pct": round(w_hits / max(1, w_opps) * 100.0, 4),
            "samernd_crossslot_pair_pct": round(cs_exp / max(1, w_opps) * 100.0, 4),
            "ratio": round((w_hits / max(1e-9, cs_exp)), 4),
            "diff_pp": round(within_vs_cs["diff_pp"], 4),
            "ci95_pp": [round(x, 4) for x in within_vs_cs["ci95_pp"]],
            "p_two_sided": round(within_vs_cs["p_two_sided"], 5),
        },
    }

    # ------------------------------------------------------------------
    # 3. Exact within-(vid, rnd, lv) matched Lag-1 by Round Phase & Length
    # ------------------------------------------------------------------
    vrl_groups = collections.defaultdict(list)
    for i in range(len(r)):
        if not rcb[i] or rspec[i] or rmut[i] or rfrz[i] or len(rcards[i]) < 3:
            continue
        vrl_groups[(str(rvids[i]), int(rrnd[i]), int(rlv[i]))].append(i)

    def eval_exact_matched(filter_fn):
        m_obs = collections.defaultdict(float)
        m_nul = collections.defaultdict(float)
        m_w = collections.defaultdict(float)
        n_grp = 0
        for (v, rn, lv), idxs in vrl_groups.items():
            if len(idxs) < 3 or not filter_fn(rn, lv, len(idxs)):
                continue
            n_grp += 1
            m = len(idxs)
            # Observed adjacent Lag-1 cross-slot hits / opps
            oh = oo = 0
            for t in range(m - 1):
                c1, c2 = rcards[idxs[t]], rcards[idxs[t + 1]]
                for s1, o1, _ in c1:
                    for s2, o2, _ in c2:
                        if s1 != s2:
                            oo += 1
                            if o1 == o2:
                                oh += 1
            # Exact all-pairs (a < b) within same (v, rn, lv) cross-slot expectation!
            # Under random permutation of the m rolls in this group, expected Lag-1 rate equals exact unordered-pair mean!
            ah = ao = 0
            for a in range(m):
                ca = rcards[idxs[a]]
                for b in range(a + 1, m):
                    cb = rcards[idxs[b]]
                    for s1, o1, _ in ca:
                        for s2, o2, _ in cb:
                            if s1 != s2:
                                ao += 1
                                if o1 == o2:
                                    ah += 1
            if oo > 0 and ao > 0:
                m_obs[v] += oh
                m_nul[v] += (ah / ao) * oo
                m_w[v] += oo
        res = htv.cluster_ratio_diff(m_obs, m_w, m_nul, m_w, n_boot=500, seed=20261212)
        res["n_groups"] = n_grp
        return res

    exact_phase = {
        "early_r1_r5": eval_exact_matched(lambda rn, lv, m: rn <= 5),
        "mid_r6_r10": eval_exact_matched(lambda rn, lv, m: 6 <= rn <= 10),
        "late_r11_r15": eval_exact_matched(lambda rn, lv, m: rn >= 11),
        "short_3_5d": eval_exact_matched(lambda rn, lv, m: 3 <= m <= 5),
        "long_ge10d": eval_exact_matched(lambda rn, lv, m: m >= 10),
    }

    # ------------------------------------------------------------------
    # 4. PRNG Tier-Reversal Check (Zero-Miracle L5->T5 & L6->T6)
    # ------------------------------------------------------------------
    prng_rev = {}
    for target_lv, target_tier in [(5, 5), (6, 6)]:
        h_hi = collections.defaultdict(float)
        n_hi = collections.defaultdict(float)
        h_lo = collections.defaultdict(float)
        n_lo = collections.defaultdict(float)
        for v, idxs in by_vid.items():
            prev_i = None
            for i in idxs:
                if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or int(rlv[i]) != target_lv or len(rcards[i]) < 4:
                    prev_i = None
                    continue
                if prev_i is not None and int(rrnd[prev_i]) == int(rrnd[i]):
                    prev_has = any(tr == target_tier for _, _, tr in rcards[prev_i])
                    cur_hi = sum(1 for _, _, tr in rcards[i] if tr == target_tier)
                    cur_n = len(rcards[i])
                    if prev_has:
                        h_hi[v] += cur_hi
                        n_hi[v] += cur_n
                    else:
                        h_lo[v] += cur_hi
                        n_lo[v] += cur_n
                prev_i = i
        res = htv.cluster_ratio_diff(h_hi, n_hi, h_lo, n_lo, n_boot=500, seed=20261213 + target_lv)
        prng_rev[f"L{target_lv}_T{target_tier}"] = {
            "n_matches": res.get("n_matches", 0),
            "rate_after_hi_pct": round(res.get("rate1_pct", 0.0), 3),
            "rate_after_0_pct": round(res.get("rate2_pct", 0.0), 3),
            "diff_pp": round(res.get("diff_pp", 0.0), 3),
            "ci95_pp": [round(x, 3) for x in res.get("ci95_pp", [0.0, 0.0])],
            "p_two_sided": round(res.get("p_two_sided", 1.0), 4),
        }

    # ------------------------------------------------------------------
    # 5. Official L1..L6 Tier Probabilities vs Zero-Miracle Observed
    # ------------------------------------------------------------------
    obs_t = {lv: np.zeros(6) for lv in range(1, 7)}
    for i in range(len(r)):
        if not rzm[i] or rspec[i] or rmut[i] or rfrz[i]:
            continue
        lv = int(rlv[i])
        if 1 <= lv <= 6:
            for _, _, tr in rcards[i]:
                if 1 <= tr <= lv:
                    obs_t[lv][tr - 1] += 1
    tier_odds = {}
    for lv in range(1, 7):
        tot = obs_t[lv].sum()
        obs_pct = obs_t[lv] / max(1, tot) * 100.0
        tier_odds[str(lv)] = {
            "n_slots": int(tot),
            "theory_pct": [round(float(x), 2) for x in theo_tier[lv][:lv]],
            "obs_pct": [round(float(x), 2) for x in obs_pct[:lv]],
        }

    # ------------------------------------------------------------------
    # 6. 5-Slot Marginal Uniformity (Zero-Miracle L5 T5 & L6 T6)
    # ------------------------------------------------------------------
    slot_unif = {}
    for target_lv, target_tier in [(5, 5), (6, 6)]:
        hits_s = np.zeros(5, dtype=np.int64)
        tot_s = np.zeros(5, dtype=np.int64)
        for i in range(len(r)):
            if not rzm[i] or rspec[i] or rmut[i] or rfrz[i] or int(rlv[i]) != target_lv:
                continue
            if len(rcards[i]) != 5:
                continue
            for s, _, tr in rcards[i]:
                tot_s[s] += 1
                if tr == target_tier:
                    hits_s[s] += 1
        table = np.vstack([hits_s, tot_s - hits_s])
        chi2_v, p_v, _, _ = stats.chi2_contingency(table) if tot_s.min() > 0 else (0.0, 1.0, 4, None)
        slot_unif[f"L{target_lv}_T{target_tier}"] = {
            "total_slots": int(tot_s.sum()),
            "rates_pct": [round(float(hits_s[s] / max(1, tot_s[s]) * 100.0), 2) for s in range(5)],
            "chi2": round(float(chi2_v), 3),
            "p_value": round(float(p_v), 4),
        }

    # ------------------------------------------------------------------
    # 7. Per-Tier Same-Round vs Next-Round Conditional Return (Tests "Per-Round Exclude k=1 High-Tier Op"!)
    #    Compare Lag 1..3 cross-slot SAME-OP hit rate conditioned on card tier t (T1..T6) in same round vs next round (same shop_level)
    # ------------------------------------------------------------------
    tier_sr_nr = {}
    for tr_target in range(1, 7):
        y1m = collections.defaultdict(float); n1m = collections.defaultdict(float)
        y2m = collections.defaultdict(float); n2m = collections.defaultdict(float)
        for v, idxs in by_vid.items():
            # Build clean rolls per match
            clean = [i for i in idxs if rcb[i] and not rspec[i] and not rmut[i] and not rfrz[i] and len(rcards[i]) >= 3]
            for a_pos in range(len(clean)):
                i1 = clean[a_pos]
                lv1 = int(rlv[i1]); rn1 = int(rrnd[i1])
                c1_t = [(s, o) for s, o, tr in rcards[i1] if tr == tr_target]
                if not c1_t:
                    continue
                for step in (1, 2, 3):
                    b_pos = a_pos + step
                    if b_pos >= len(clean):
                        break
                    i2 = clean[b_pos]
                    if int(rlv[i2]) != lv1:
                        continue
                    dr = int(rrnd[i2]) - rn1
                    if dr not in (0, 1):
                        continue
                    c2 = rcards[i2]
                    h = o_cnt = 0
                    for s1, op1 in c1_t:
                        for s2, op2, tr2 in c2:
                            if s1 != s2 and tr2 == tr_target:
                                o_cnt += 1
                                if op1 == op2:
                                    h += 1
                    if o_cnt > 0:
                        if dr == 0:
                            y1m[v] += h; n1m[v] += o_cnt
                        else:
                            y2m[v] += h; n2m[v] += o_cnt
        res = htv.cluster_ratio_diff(y1m, n1m, y2m, n2m, n_boot=500, seed=20261220 + tr_target)
        # Note: conditional on BOTH slots being tier `tr_target`, base repeat rate is ~1/K_t!
        # If per-round pack excludes k=1 op of tier t (out of K_t active ops), same-round rate multiplies by K_t/(K_t - 1)!
        # So expected diff_pp under "exclude 1 op of this tier" is rate2_pct / (K_t - 1) ~ rate2_pct^2 / (100 - rate2_pct)!
        r2 = res.get("rate2_pct", 0.0)
        k_eff = 100.0 / r2 if r2 > 0 else 20.0
        exp_excl1_pp = r2 / max(1.0, k_eff - 1.0)
        tier_sr_nr[f"T{tr_target}"] = {
            "n_matches": res.get("n_matches", 0),
            "N_same_rnd": res.get("N1", 0),
            "N_next_rnd": res.get("N2", 0),
            "same_rnd_within_tier_pct": round(res.get("rate1_pct", 0.0), 3),
            "next_rnd_within_tier_pct": round(r2, 3),
            "diff_pp": round(res.get("diff_pp", 0.0), 3),
            "ci95_pp": [round(x, 3) for x in res.get("ci95_pp", [0.0, 0.0])],
            "p_two_sided": round(res.get("p_two_sided", 1.0), 4),
            "implied_active_ops_K": round(k_eff, 1),
            "predicted_excl1_op_pp": round(exp_excl1_pp, 3),
            "p_reject_excl1_op": round(float(stats.norm.cdf((res.get("diff_pp", 0.0) - exp_excl1_pp) / max(1e-9, res.get("se_used_pp", 1.0)))), 5),
        }

    return {
        "label": label,
        "n_matches": int(r["video_id"].nunique()),
        "n_rolls": int(len(r)),
        "near20_curve": {
            "n_sequences": len(seqs),
            "points": near20_pts,
        },
        "same_page_audit": same_page_block,
        "exact_matched_phase_lag1": exact_phase,
        "prng_tier_reversal": prng_rev,
        "tier_odds_table": tier_odds,
        "slot_uniformity": slot_unif,
        "per_tier_excl1_blacklist_test": tier_sr_nr,
    }


def main() -> None:
    t0 = time.time()
    gd = htv.load_v311_gamedata(DATA_DIR)
    vis_ops = gd["visible_ops"]
    cfg = json.load(open(DATA_DIR / "config.json", encoding="utf-8"))
    pc_4p = {int(k): int(v) * int(cfg["economy"]["coopPoolMultiplier"]) for k, v in cfg["economy"]["poolCopies"].items()}

    # Theoretical average L1..L6 tier shares & L4..L6 5-slot without-replacement multiplicity across 300 bans
    rng = np.random.default_rng(2026)
    core_b, addon_b = list(gd["core_bonds"]), list(gd["addon_bonds"])
    vis_list = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in vis_ops.items()]
    theo_tier = {lv: np.zeros(6) for lv in range(1, 7)}
    theo_mult = {lv: np.zeros(5) for lv in [4, 5, 6]}
    N_BANS = 300
    for _ in range(N_BANS):
        oc_off = set(rng.choice(core_b, 5, replace=False))
        oa_off = set(rng.choice(addon_b, 5, replace=False))
        t_cop = np.zeros(6)
        act_ops = []
        for _, tr, oc, oa in vis_list:
            act = (not oc.issubset(oc_off)) if oc else (not oa.issubset(oa_off) if oa else True)
            if act:
                cp = pc_4p[tr]
                t_cop[tr - 1] += cp
                act_ops.append((tr, cp))
        for lv in range(1, 7):
            sub = t_cop[:lv]
            theo_tier[lv][:lv] += sub / sub.sum()
        for lv in [4, 5, 6]:
            theo_mult[lv] += exact_probs_no_rep([cp for tr, cp in act_ops if tr <= lv])
    for lv in range(1, 7):
        theo_tier[lv] = theo_tier[lv] / N_BANS * 100.0
    for lv in [4, 5, 6]:
        theo_mult[lv] = theo_mult[lv] / N_BANS

    rolls = pd.read_parquet(DS / "rolls_raw_clean.parquet")
    draws = pd.read_parquet(DS / "card_draws_clean.parquet")
    rewards = pd.read_parquet(DS / "reward_offers_clean.parquet")
    rolls, draws, rewards, _ = htv.split_multimatch_vods(rolls, draws, rewards)

    res_all = run_era("ALL", rolls, gd, theo_tier, theo_mult)
    r_post = rolls[rolls["patch_era"].astype(str) == "v3_1_1_post1202"].reset_index(drop=True)
    res_post = run_era("POST_1202", r_post, gd, theo_tier, theo_mult)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "all": res_all, "post_1202": res_post}
    out_p = VP / "data" / "v5_dual_era_extras.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_p} in {time.time() - t0:.1f}s")

    # Concise summary printout
    for key in ["all", "post_1202"]:
        d = out[key]
        print(f"\n================ {d['label']} ({d['n_matches']} matches, {d['n_rolls']:,} rolls) ================")
        sp = d["same_page_audit"]
        print(f"  Same-Page (ver N={sp['n_pages_verified']:,}, excl {sp['n_excluded_audited_special_or_cv']} audited): hist={sp['hist_verified']} pct={sp['pct_verified']}")
        print(f"  Untouched 4P No-Rep Exp N: {sp['untouched_4p_norep_theory_expected_n']}")
        wc = sp["within_page_vs_samernd_crossslot"]
        print(f"  Within-Page vs SameRnd-CrossSlot: {wc['within_page_pair_pct']:.4f}% vs {wc['samernd_crossslot_pair_pct']:.4f}% | ratio={wc['ratio']} diff={wc['diff_pp']:+.4f}pp CI={wc['ci95_pp']} p={wc['p_two_sided']}")
        n20 = d["near20_curve"]
        p10 = n20["points"][9]; p20 = n20["points"][19]
        print(f"  Near-20 ({n20['n_sequences']} seqs): k=10 {p10['obs']:.2f} vs {p10['null']:.2f} (p={p10['p']}); k=20 {p20['obs']:.2f} vs {p20['null']:.2f} (p={p20['p']})")
        print("  Exact matched Phase Lag-1:")
        for ph, pv in d["exact_matched_phase_lag1"].items():
            print(f"    {ph:14s} (g={pv['n_groups']:4d}): diff={pv['diff_pp']:+.3f}pp CI=[{pv['ci95_pp'][0]:+.3f},{pv['ci95_pp'][1]:+.3f}] p={pv['p_two_sided']:.3f}")
        print("  PRNG tier-reversal:", d["prng_tier_reversal"])
        print("  5-Slot uniformity:", d["slot_uniformity"])
        print("  Per-tier 'exclude 1 op per round' test (within-tier same-rnd vs next-rnd):")
        for tk, tv in d["per_tier_excl1_blacklist_test"].items():
            print(f"    {tk}: same={tv['same_rnd_within_tier_pct']:5.2f}% vs next={tv['next_rnd_within_tier_pct']:5.2f}% | diff={tv['diff_pp']:+.3f}pp CI={tv['ci95_pp']} | pred_excl1=+{tv['predicted_excl1_op_pp']:.3f}pp | p_reject_excl1={tv['p_reject_excl1_op']:.4f}")


if __name__ == "__main__":
    main()
