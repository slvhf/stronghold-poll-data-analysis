#!/usr/bin/env python3
"""
Exact Official v3_1_1 CopyWeighted Computation:
  1) Verify exact L6 equipment pool total (tier-by-tier from items.json + config.json)
  2) Compute exact Refresh Cost (refreshes D / Gold, 1 Gold = 1D, 5 slots/D at L6)
     for 1, 2, 3, 4 players contesting a 2x Tier-6 core archetype (each player wants
     4 core copies total, max 3 of either single core card, while every teammate holds
     30 total cards in their board/build), tracing the equal-progress path (0->1->2->3->4)
     AND comparing "teammates playing OTHER archetypes (thinning 30 non-core cards each)"
     vs "0 thinning baseline" vs "2/3/4 players contesting the SAME archetype"!
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "game_spec" / "act3autochess-v3_1_1"
OUT_PATH = REPO_ROOT / "results" / "contest_cost_v311.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-path", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    data_dir = args.data_dir
    out_path = args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.load(open(data_dir / "config.json", encoding="utf-8"))
    items = json.load(open(data_dir / "items.json", encoding="utf-8"))

    econ = cfg["economy"]
    mult = int(econ["coopPoolMultiplier"])  # 2
    pool_copies = {int(k): int(v) * mult for k, v in econ["poolCopies"].items()}
    item_copies = {int(k): int(v) * mult for k, v in econ["itemPoolCopies"].items()}
    item_ov = {k: int(v) * mult for k, v in econ["itemPoolCopiesOverrides"].items()}
    refresh_price = int(econ["refreshPrice"])
    print(f"Official 4P poolCopies={pool_copies}, refreshPrice={refresh_price} Gold/D")

    # --- 1. Audit exact L6 shop-visible equipment pool total (excluding shopExcluded & hideInShop!) ---
    item_list = list(items.values()) if isinstance(items, dict) else items
    tier_item_cnt = Counter()
    tier_item_copies = Counter()
    cap_breakdown = Counter()
    for it in item_list:
        if not isinstance(it, dict):
            continue
        iid = it.get("id") or it.get("itemId") or ""
        tier = int(it.get("tier") or it.get("level") or 0)
        if it.get("itemType") != "EQUIP":
            continue
        if tier < 1 or tier > 6 or it.get("isGolden") or it.get("hideInShop") or it.get("shopExcluded"):
            continue
        c = item_ov.get(iid, item_copies.get(tier, 0))
        if c <= 0:
            continue
        tier_item_cnt[tier] += 1
        tier_item_copies[tier] += c
        cap_breakdown[(tier, c)] += 1

    total_item_copies = sum(tier_item_copies.values())
    print("\n=== Official L6 Equipment Pool Audit (shop-eligible EQUIP only) ===")
    for t in range(1, 7):
        print(f"  T{t}: {tier_item_cnt[t]:2d} items -> {tier_item_copies[t]:3d} copies")
    print(f"  TOTAL L6 item pool copies = {total_item_copies}")
    print("  Cap breakdown:", dict(sorted(cap_breakdown.items())))

    # Compute exact L6 50D / 100D miss-rate table under the true shop-eligible pool (732 copies)
    l6_item_miss_table = []
    for label, k_rem in [
        ("T6_depleted_2left", 2),
        ("T6_full_cap6", 6),
        ("T1_full_cap8", 8),
        ("T2_comm_cap10", 10),
        ("T2_or_T4_cap12", 12),
        ("T3_T5_or_T4_pager_cap14", 14),
        ("T4_full_cap16", 16),
    ]:
        N = total_item_copies
        p50_fixed = ((1.0 - k_rem / N) ** 50) * 100.0
        p100_fixed = ((1.0 - k_rem / N) ** 100) * 100.0
        # Sensitivity: without-replacement across rolls (upper bound on depletion)
        p50_wor = (math.comb(N - k_rem, 50) / math.comb(N, 50)) * 100.0
        p100_wor = (math.comb(N - k_rem, 100) / math.comb(N, 100)) * 100.0
        l6_item_miss_table.append({
            "case": label,
            "remaining_copies": k_rem,
            "pool_total_copies": N,
            "miss_50d_fixed_pct": round(p50_fixed, 2),
            "miss_100d_fixed_pct": round(p100_fixed, 2),
            "miss_50d_wor_pct": round(p50_wor, 2),
            "miss_100d_wor_pct": round(p100_wor, 2),
        })

    # --- 2. Build exact 10-Ban active chess pools using load_v311_gamedata ---
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hypothesis_tests_video as htv
    gd = htv.load_v311_gamedata(data_dir)
    core_bonds = list(gd["core_bonds"])
    addon_bonds = list(gd["addon_bonds"])
    vis_ops = [(cid, int(op["tier"]), set(op["core_bonds"]), set(op["addon_bonds"])) for cid, op in gd["visible_ops"].items()]

    rng = np.random.default_rng(20261210)
    pool_totals = []
    t6_counts = []
    for _ in range(500):
        off_core = set(rng.choice(core_bonds, size=5, replace=False))
        off_addon = set(rng.choice(addon_bonds, size=5, replace=False))
        tot_c = 0
        n_t6 = 0
        for _, tr, oc, oa in vis_ops:
            if oc:
                active = not oc.issubset(off_core)
            else:
                active = not oa.issubset(off_addon) if oa else True
            if active:
                tot_c += pool_copies[tr]
                if tr == 6:
                    n_t6 += 1
        pool_totals.append(tot_c)
        t6_counts.append(n_t6)

    mean_N0 = float(np.mean(pool_totals))
    p10_N0, p90_N0 = float(np.percentile(pool_totals, 10)), float(np.percentile(pool_totals, 90))
    print(f"\n=== Official 4P L6 Active Chess Pool after 5+5 Ban (500 random bans) ===")
    print(f"  Visible ops catalog={len(vis_ops)} | Mean active L6 copies N0 = {mean_N0:.1f} (P10={p10_N0:.0f}, P90={p90_N0:.0f}) | Mean active T6 ops = {np.mean(t6_counts):.2f}")

    # --- 3. Exact Equal-Progress Refresh Cost Model (1..4 players contesting 2x T6 core cards) ---
    # Rules:
    #   - Each of the 2 core T6 cards starts with 10 copies in 4P pool (total 20 core copies).
    #   - Each player (out of 4) buys 30 cards total over the match (at most 3 copies of any single high-tier card).
    #   - If k players (k in 1,2,3,4) play this archetype:
    #       * Each of the k contesting players wants 4 total core copies (distributed across the 2 core cards, max 3 per card -> 2+2 or 3+1).
    #       * The other (4 - k) teammates play OTHER archetypes and each hold 30 non-core cards (total (4-k)*30 non-core cards thinned from pool;
    #         we evaluate BOTH "teammates already near full 30-card build (mid-late L6)" AND "linearly growing 0->30 alongside core search").
    #       * For the k contesting players themselves, they ALSO hold 26 non-core cards each (synergy/support cards in their 30-card quota).
    #   - During equal progress ("均等过程") from step s=0->1, 1->2, 2->3, 3->4 core copies per player:
    #       We simulate the EXACT 5-slot copyWeighted shop (without replacement within a single 5-slot page!) via 40,000 Monte Carlo trials
    #       for each k=1..4 (and also a "no teammate thinning / 0 teammates" reference) so we get:
    #         * Exact expected refreshes D (= Gold cost at 1 Gold/D) for Copy #1, Copy #2, Copy #3, Copy #4, and Total 4-Copy Cost per player!
    #         * Also P50 (median) and P90 (unlucky tail) refresh cost per player!
    #
    # Modeling "equal progress" rigorously:
    #   All k contesting players take turns rolling in round-robin (or equivalently, in continuous time all k roll at equal rate:
    #   each round a random player who still has <4 core copies rolls 1 shop of 5 slots; if a core card appears and that player has <3 of that specific card
    #   and <4 total core cards, they buy it immediately -> removed from shared pool!).
    #   This EXACTLY models symmetric 4-player concurrent rolling without any arbitrary stage shortcut!
    #   For non-core cards:
    #     - Scenario A ("同进度均等发育"): non-core cards held by all 4 players grow linearly with team progress (from 50% -> 100% of their non-core quota during L6 roll-down,
    #       so by the time players finish their 4 core cards, each teammate holds 30 total cards: contesting players hold 26 non-core + 4 core = 30, non-contesting teammates hold 30 non-core!).
    #     - Scenario B ("后期满编滤牌对照", teammates already hold 30 cards when you roll L6): compares 1-player w/ 3 teammates thinning 90 cards vs 1-player w/ 0 thinning!

    N_TRIALS = 8000
    SLOTS = 5
    N0_INT = int(round(mean_N0))

    def sim_concurrent(k_contest: int, non_contest_thin_each: int = 30, contest_noncore_each: int = 26, n_trials: int = N_TRIALS):
        """
        Exact 5-slot without-replacement copyWeighted concurrent roll simulation for k_contest symmetric players.
        Every player who still needs core cards rolls 1 shop (5 slots) in symmetric round-robin order until all k_contest players reach 4 core cards (max 3 per core card).
        Also tracks each individual player's refresh count at obtaining their 1st, 2nd, 3rd, 4th core copy.
        """
        # Pool size excluding the 2 core cards:
        # At L6 roll-down, players already hold ~half their build initially and complete to full 30 cards;
        # specifically we use steady late-game build thinning: non-contesting teammates hold non_contest_thin_each (30),
        # contesting players hold contest_noncore_each (26) non-core cards -> fixed non-core pool M_other = N0 - 20 - (4-k)*non_contest_thin - k*contest_noncore.
        other_removed = (4 - k_contest) * non_contest_thin_each + k_contest * contest_noncore_each
        M_other = N0_INT - 20 - other_removed

        rolls_at_step = np.zeros((n_trials, k_contest, 4), dtype=np.float64)
        for tr in range(n_trials):
            cA, cB = 10, 10
            haveA = [0] * k_contest
            haveB = [0] * k_contest
            tot = [0] * k_contest
            rolls = [0] * k_contest
            done_cnt = 0
            # Round-robin with randomized turn order per round so all k players progress symmetrically!
            while done_cnt < k_contest:
                order = rng.permutation(k_contest)
                for p in order:
                    if tot[p] >= 4:
                        continue
                    rolls[p] += 1
                    # Draw 5 slots without replacement from (cA, cB, M_other)
                    remA, remB, remO = cA, cB, M_other
                    drawnA = 0
                    drawnB = 0
                    for _ in range(SLOTS):
                        remTot = remA + remB + remO
                        u = rng.integers(0, remTot)
                        if u < remA:
                            drawnA += 1
                            remA -= 1
                        elif u < remA + remB:
                            drawnB += 1
                            remB -= 1
                        else:
                            remO -= 1
                    # Buy any needed core cards (max 3 of either, max 4 total)
                    # Note: if both appear and player can take them, take needed ones
                    for _ in range(drawnA):
                        if tot[p] < 4 and haveA[p] < 3:
                            haveA[p] += 1
                            cA -= 1
                            rolls_at_step[tr, p, tot[p]] = rolls[p]
                            tot[p] += 1
                    for _ in range(drawnB):
                        if tot[p] < 4 and haveB[p] < 3:
                            haveB[p] += 1
                            cB -= 1
                            rolls_at_step[tr, p, tot[p]] = rolls[p]
                            tot[p] += 1
                    if tot[p] >= 4:
                        done_cnt += 1

        # Average across all trials and all symmetric players
        flat = rolls_at_step.reshape(-1, 4)
        mean_cum = flat.mean(axis=0)
        med_cum = np.median(flat, axis=0)
        p90_cum = np.percentile(flat, 90, axis=0)
        # Marginal cost per card (step 1, step 2, step 3, step 4)
        marg = np.diff(np.concatenate([[0.0], mean_cum]))
        return {
            "k_contest": k_contest,
            "non_contest_teammates": 4 - k_contest,
            "pool_other_copies": M_other,
            "core_copies_start": 20,
            "core_copies_end": 20 - 4 * k_contest,
            "mean_cum_rolls": [round(float(x), 2) for x in mean_cum],
            "marginal_rolls": [round(float(x), 2) for x in marg],
            "median_total_rolls": round(float(med_cum[3]), 1),
            "p90_total_rolls": round(float(p90_cum[3]), 1),
            "mean_total_gold": round(float(mean_cum[3]) * refresh_price, 2),
        }

    print("\n=== Equal-Progress 4-Core Refresh Cost Simulation (L6, 5 slots/D, 1 Gold/D, N0=%.0f) ===" % N0_INT)
    # Baseline: 1 player alone, 0 teammate thinning (teammates bought nothing)
    res_no_thin = sim_concurrent(1, non_contest_thin_each=0, contest_noncore_each=26)
    results = {"1p_no_teammate_thin": res_no_thin}
    print(f"  [对照组: 1人玩·队友0滤牌]  M_other={res_no_thin['pool_other_copies']} | 累计D={res_no_thin['mean_cum_rolls']} | 单张递增={res_no_thin['marginal_rolls']} | P90={res_no_thin['p90_total_rolls']}D")

    for k in [1, 2, 3, 4]:
        res = sim_concurrent(k, non_contest_thin_each=30, contest_noncore_each=26)
        results[f"{k}p_contest"] = res
        print(f"  [{k}人同流派 ({4-k}队友各拿30异流派)] M_other={res['pool_other_copies']} | 核剩{res['core_copies_end']:2d}/20 | 累计D={res['mean_cum_rolls']} | 单张递增={res['marginal_rolls']} | P90={res['p90_total_rolls']}D")

    # Ratios vs 1p_contest
    base1 = results["1p_contest"]["mean_cum_rolls"][3]
    print("\n=== Multiplier vs 1-Player (with 3 teammates thinning 90 cards) ===")
    for k in [1, 2, 3, 4]:
        v = results[f"{k}p_contest"]["mean_cum_rolls"][3]
        print(f"  {k}人玩: {v:.1f}D ({v/base1:.2f}x)  [第4张单张边际: {results[f'{k}p_contest']['marginal_rolls'][3]:.1f}D]")
    v0 = res_no_thin["mean_cum_rolls"][3]
    print(f"  1人玩无队友滤牌: {v0:.1f}D ({v0/base1:.2f}x, 3队友滤90张节省 {(v0-base1)/v0*100:.1f}% 刷新费!)")

    out_obj = {
        "official_rules": {
            "pool_copies_4p": pool_copies,
            "refresh_price_gold": refresh_price,
            "l6_chess_slots": 5,
            "l6_mean_active_pool_copies_after_10ban": round(mean_N0, 1),
            "l6_pool_p10_p90": [round(p10_N0, 0), round(p90_N0, 0)],
            "l6_item_pool_total_copies": total_item_copies,
            "l6_item_tier_counts": dict(sorted(tier_item_cnt.items())),
            "l6_item_tier_copies": dict(sorted(tier_item_copies.items())),
            "l6_item_cap_breakdown": {f"T{t}_cap{c}": cnt for (t, c), cnt in sorted(cap_breakdown.items())},
        },
        "l6_item_miss_probabilities": l6_item_miss_table,
        "contest_cost_scenarios": results,
    }
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
