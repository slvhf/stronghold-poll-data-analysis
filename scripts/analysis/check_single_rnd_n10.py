#!/usr/bin/env python3
"""
Verify n=10 consecutive refreshes P(x times) STRICTLY WITHIN A SINGLE TRUE ROUND
(using 378fb93's assign_true_round_seq) so there are ZERO cross-round pool drifts
and ZERO round-boundary frozen-slot leaks!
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


def run_single_true_round_n10(label: str, rolls: pd.DataFrame, gd_311: dict, gd_31: dict) -> dict:
    vis_311 = gd_311["visible_ops"]
    vis_31 = gd_31["visible_ops"]
    id2n_311 = {c: op["name"] for c, op in vis_311.items()}
    id2n_31 = {c: op["name"] for c, op in vis_31.items()}
    valid_names = set(id2n_311.values()) | set(id2n_31.values())

    r = htv.assign_true_round_seq(rolls, pd.DataFrame())[0] if hasattr(htv, "assign_true_round_seq") else rolls.copy()
    tr_col = "true_round_seq" if "true_round_seq" in r.columns else "round"
    r = r.sort_values(["video_id", "refresh_seq_in_match"]).reset_index(drop=True)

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
    for (vid, tr_s, lv), grp in r.groupby(["video_id", tr_col, "shop_level"], sort=False):
        lv_i = int(lv)
        if lv_i < 4 or lv_i > 6:
            continue
        seq_rolls = []
        for idx in grp.index.to_numpy():
            if not rcb[idx] or rspec[idx] or rmut[idx] or rfrz[idx]:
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
            for v in cnt.values():
                obs_c[si, min(v, 5)] += 1.0
            obs_c[si, 0] += max(0.0, K_lv - len(cnt))
        obs_m[si] /= len(starts); obs_c[si] /= (len(starts) * K_lv)

        for _ in range(150):
            idxs = rng.choice(L, size=10, replace=False)
            cnt = collections.Counter(o for i0 in idxs for o in seq_rolls[i0])
            shuf_m[si, min(max(cnt.values()), 6) - 1] += 1.0
            for v in cnt.values():
                shuf_c[si, min(v, 5)] += 1.0
            shuf_c[si, 0] += max(0.0, K_lv - len(cnt))
        shuf_m[si] /= 150; shuf_c[si] /= (150 * K_lv)

    tot_s = max(1, len(seqs))
    th_c = sum(th_c_lv[lv] * lv_w[lv] for lv in lv_w) / tot_s
    th_m = sum(th_m_lv[lv] * lv_w[lv] for lv in lv_w) / tot_s

    print(f"\n=== TRUE SINGLE-ROUND n=10 (L4-6, >=14 5-slot rolls): {label} (seqs={len(seqs)}, lv={dict(sorted(lv_w.items()))}) ===")
    print("  Per-active-card P(x times in 10 rolls):")
    rows_c = []
    for j, lb in enumerate(["0次", "1次", "2次", "3次", "4次", "≥5次"]):
        o = obs_c[:, j].mean() * 100; s = shuf_c[:, j].mean() * 100; t = th_c[j] * 100
        d = (obs_c[:, j] - shuf_c[:, j]) * 100
        se = d.std(ddof=1) / math.sqrt(max(1, len(d)))
        p = float(2 * stats.t.sf(abs(d.mean() / max(se, 1e-9)), df=max(1, len(d) - 1)))
        print(f"    {lb:4s}: Obs={o:6.3f}% | Shuf={s:6.3f}% | Theory={t:6.3f}% | diff={d.mean():+.3f}pp (p={p:.3f})")
        rows_c.append({"x_label": lb, "obs_pct": round(float(o), 3), "shuf_pct": round(float(s), 3), "theory_pct": round(float(t), 3), "diff_obs_vs_shuf_pp": round(float(d.mean()), 3), "p_obs_vs_shuf": round(p, 4)})
    print("  Window MAX card P(max == x in 10 rolls):")
    rows_m = []
    for j, lb in enumerate(["1次", "2次", "3次", "4次", "5次", "≥6次"]):
        o = obs_m[:, j].mean() * 100; s = shuf_m[:, j].mean() * 100; t = th_m[j] * 100
        d = (obs_m[:, j] - shuf_m[:, j]) * 100
        se = d.std(ddof=1) / math.sqrt(max(1, len(d)))
        p = float(2 * stats.t.sf(abs(d.mean() / max(se, 1e-9)), df=max(1, len(d) - 1)))
        print(f"    {lb:4s}: Obs={o:6.2f}% | Shuf={s:6.2f}% | Theory={t:6.2f}% | diff={d.mean():+.2f}pp (p={p:.3f})")
        rows_m.append({"x_label": lb, "obs_pct": round(float(o), 3), "shuf_pct": round(float(s), 3), "theory_pct": round(float(t), 3), "diff_obs_vs_shuf_pp": round(float(d.mean()), 3), "p_obs_vs_shuf": round(p, 4)})
    return {"n_sequences": len(seqs), "level_mix": dict(sorted(lv_w.items())), "per_active_card_prob": rows_c, "max_card_exact_prob": rows_m}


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
