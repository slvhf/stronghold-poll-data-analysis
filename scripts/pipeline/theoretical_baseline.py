"""Theoretical shop-roll baseline comparator for Arknights Stronghold Protocol (act3autochess-v3_1_1).

Computes exact analytical shop distributions under the current [ASSUMED] copy-weighted
JS + C++ simulator model (regulation-eval/game/server/match/pool.js &
sim-native/src/match/coop4/shared_pool.cpp), plus hypergeometric (copy-without-replacement)
reference baselines, for comparing against empirical Bilibili 4-player Abyss VOD data.

Standard-library only; no external dependencies required.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

DEFAULT_SPEC_PATH = Path(__file__).with_name("v3_1_1_shop_spec.json")
ALL_LEVELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)


def load_spec(path: Path | str | None = None) -> dict:
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _bond_alias_map(spec: dict) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for b in spec["bonds"]:
        bid = b["bondId"]
        aliases[bid] = bid
        aliases[bid.lower()] = bid
        if b.get("name"):
            aliases[b["name"]] = bid
    return aliases


def normalize_bond_ids(spec: dict, bond_ids: Iterable[str] | None) -> frozenset[str]:
    if not bond_ids:
        return frozenset()
    aliases = _bond_alias_map(spec)
    out = set()
    for raw in bond_ids:
        if raw in aliases:
            out.add(aliases[raw])
        elif isinstance(raw, str) and raw.lower() in aliases:
            out.add(aliases[raw.lower()])
        else:
            raise ValueError(f"Unknown bond identifier or name: {raw!r}")
    return frozenset(out)


def resolve_banned_bonds(
    spec: dict,
    *,
    banned_core_bonds: Iterable[str] | None = None,
    active_core_bonds: Iterable[str] | None = None,
    banned_addon_bonds: Iterable[str] | None = None,
    active_addon_bonds: Iterable[str] | None = None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return (banned_core, banned_addon, all_off_bonds) after validating inputs."""
    if banned_core_bonds is not None and active_core_bonds is not None:
        raise ValueError("Pass at most one of banned_core_bonds or active_core_bonds.")
    if banned_addon_bonds is not None and active_addon_bonds is not None:
        raise ValueError("Pass at most one of banned_addon_bonds or active_addon_bonds.")

    all_core = frozenset(b["bondId"] for b in spec["bonds"] if b["isCore"])
    drawable_addon = frozenset(spec["ban_rules"]["drawableAddonBonds"])
    all_addon = frozenset(b["bondId"] for b in spec["bonds"] if not b["isCore"])
    static_off = frozenset(spec["ban_rules"].get("staticInactiveBondsInAbyss", ()))

    if banned_core_bonds is not None:
        b_core = normalize_bond_ids(spec, banned_core_bonds)
        if not b_core.issubset(all_core):
            raise ValueError(f"Non-core bond in banned_core_bonds: {sorted(b_core - all_core)}")
    elif active_core_bonds is not None:
        a_core = normalize_bond_ids(spec, active_core_bonds)
        if not a_core.issubset(all_core):
            raise ValueError(f"Non-core bond in active_core_bonds: {sorted(a_core - all_core)}")
        b_core = all_core - a_core
    else:
        b_core = frozenset()

    if banned_addon_bonds is not None:
        b_addon = normalize_bond_ids(spec, banned_addon_bonds)
        if not b_addon.issubset(all_addon):
            raise ValueError(f"Core bond in banned_addon_bonds: {sorted(b_addon - all_addon)}")
    elif active_addon_bonds is not None:
        a_addon = normalize_bond_ids(spec, active_addon_bonds)
        if not a_addon.issubset(all_addon):
            raise ValueError(f"Core bond in active_addon_bonds: {sorted(a_addon - all_addon)}")
        b_addon = drawable_addon - a_addon
    else:
        b_addon = frozenset()

    return b_core, b_addon, (b_core | b_addon | static_off)


def card_is_banned_regulation(
    card_bonds: Sequence[str],
    off_bonds: frozenset[str],
    core_bond_ids: frozenset[str],
) -> bool:
    """Exact act3autochess-v3_1_1 `bondsExclude` / `card_excluded_by_bonds` logic.

    - If the operator carries >=1 core bond, it is banned iff ALL of its core bonds are off.
    - If the operator carries 0 core bonds (coreless), it is banned iff ALL of its addon bonds are off.
    """
    if not card_bonds:
        return False
    cores = [b for b in card_bonds if b in core_bond_ids]
    relevant = cores if cores else list(card_bonds)
    return bool(relevant) and all(b in off_bonds for b in relevant)


@dataclass(frozen=True)
class PoolState:
    """Snapshot of the chess pool, optional active DIY slots, and eligible item stock."""

    shared_chess_copies: dict[str, int]
    shared_chess_tiers: dict[str, int]
    diy_copies: dict[str, int]
    diy_tiers: dict[str, int]
    diy_min_level: dict[str, int]
    eligible_items_by_tier: dict[int, tuple[str, ...]]
    banned_core_bonds: frozenset[str]
    banned_addon_bonds: frozenset[str]
    banned_chess_ids: tuple[str, ...]
    shop_slots: dict[int, tuple[int, int]]  # level -> (n_chess, n_item)

    def chess_entries_at_level(self, shop_level: int, *, include_diy: bool = True) -> list[tuple[str, int, int]]:
        """Return list of (card_id, copies_left, tier) eligible at `shop_level`."""
        out: list[tuple[str, int, int]] = []
        for cid, left in self.shared_chess_copies.items():
            t = self.shared_chess_tiers[cid]
            if left > 0 and t <= shop_level:
                out.append((cid, left, t))
        if include_diy:
            for cid, left in self.diy_copies.items():
                t = self.diy_tiers[cid]
                if left > 0 and t <= shop_level and shop_level >= self.diy_min_level[cid]:
                    out.append((cid, left, t))
        return out


def build_pool_state(
    spec: dict,
    *,
    banned_core_bonds: Iterable[str] | None = None,
    active_core_bonds: Iterable[str] | None = None,
    banned_addon_bonds: Iterable[str] | None = None,
    active_addon_bonds: Iterable[str] | None = None,
    num_diy_t5: int = 0,
    num_diy_t6: int = 0,
    diy_copies_t5: int | None = None,
    diy_copies_t6: int | None = None,
    held_chess_copies: Mapping[str, int] | None = None,
    held_item_copies: Mapping[str, int] | None = None,
) -> PoolState:
    """Construct an exact PoolState from `v3_1_1_shop_spec.json`."""
    if not (0 <= num_diy_t5 <= 6):
        raise ValueError(f"num_diy_t5 must be in 0..6, got {num_diy_t5}")
    if not (0 <= num_diy_t6 <= 6):
        raise ValueError(f"num_diy_t6 must be in 0..6, got {num_diy_t6}")

    b_core, b_addon, off = resolve_banned_bonds(
        spec,
        banned_core_bonds=banned_core_bonds,
        active_core_bonds=active_core_bonds,
        banned_addon_bonds=banned_addon_bonds,
        active_addon_bonds=active_addon_bonds,
    )
    core_bond_ids = frozenset(b["bondId"] for b in spec["bonds"] if b["isCore"])
    pool_caps = {int(k): int(v) for k, v in spec["pool_copies_multi"].items()}
    item_caps = {int(k): int(v) for k, v in spec["item_pool_copies_multi"].items()}
    held_c = dict(held_chess_copies or {})
    held_i = dict(held_item_copies or {})

    shared_copies: dict[str, int] = {}
    shared_tiers: dict[str, int] = {}
    banned_ids: list[str] = []

    for c in spec["chess_catalog"]:
        if not c["inNormalShopPool"]:
            continue
        cid = c["chessId"]
        tier = int(c["tier"])
        if card_is_banned_regulation(c["bonds"], off, core_bond_ids):
            banned_ids.append(cid)
            continue
        cap = pool_caps[tier]
        left = max(0, cap - int(held_c.get(cid, 0)))
        shared_copies[cid] = left
        shared_tiers[cid] = tier

    c_diy5 = pool_caps[5] if diy_copies_t5 is None else int(diy_copies_t5)
    c_diy6 = pool_caps[6] if diy_copies_t6 is None else int(diy_copies_t6)
    diy_copies: dict[str, int] = {}
    diy_tiers: dict[str, int] = {}
    diy_min_level: dict[str, int] = {}
    for idx in range(1, num_diy_t5 + 1):
        cid = f"chess_char_5_diy{idx}_a"
        diy_copies[cid] = max(0, c_diy5 - int(held_c.get(cid, 0)))
        diy_tiers[cid] = 5
        diy_min_level[cid] = 5
    for idx in range(1, num_diy_t6 + 1):
        cid = f"chess_char_6_diy{idx}_a"
        diy_copies[cid] = max(0, c_diy6 - int(held_c.get(cid, 0)))
        diy_tiers[cid] = 6
        diy_min_level[cid] = 6

    items_by_tier: dict[int, list[str]] = {t: [] for t in ALL_LEVELS}
    for it in spec["item_catalog"]:
        if not it["inNormalShopPool"]:
            continue
        iid = it["itemId"]
        tier = int(it["tier"])
        cap = item_caps[tier]
        left = max(0, cap - int(held_i.get(iid, 0)))
        if left >= 1:
            items_by_tier[tier].append(iid)

    slots_cfg = spec["shop_slots_by_level"]["slots"]
    shop_slots = {int(lv): (int(v["chess"]), int(v["item"])) for lv, v in slots_cfg.items()}

    return PoolState(
        shared_chess_copies=shared_copies,
        shared_chess_tiers=shared_tiers,
        diy_copies=diy_copies,
        diy_tiers=diy_tiers,
        diy_min_level=diy_min_level,
        eligible_items_by_tier={t: tuple(v) for t, v in items_by_tier.items()},
        banned_core_bonds=b_core,
        banned_addon_bonds=b_addon,
        banned_chess_ids=tuple(sorted(banned_ids)),
        shop_slots=shop_slots,
    )


def chess_tier_probs(pool: PoolState, shop_level: int, *, include_diy: bool = True) -> dict[int, float]:
    """Exact P_sim(chess tier = t | shop_level, pool) for t=1..6."""
    tier_copies = {t: 0 for t in ALL_LEVELS}
    for _, left, t in pool.chess_entries_at_level(shop_level, include_diy=include_diy):
        tier_copies[t] += left
    total = sum(tier_copies.values())
    if total <= 0:
        return {t: 0.0 for t in ALL_LEVELS}
    return {t: tier_copies[t] / total for t in ALL_LEVELS}


def item_tier_probs(
    pool: PoolState,
    shop_level: int,
    *,
    diy_affects_item_tier_shares: bool = False,
) -> dict[int, float]:
    """Exact P_sim(item tier = t | shop_level, pool) including empty-tier fallback.

    NOTE: Both JS (pool.js:170-181) and C++ (shared_pool.cpp:493-497, economy/shop.cpp:29-35)
    compute stage-1 item tier shares from the SHARED NON-DIY chess pool (`diy_affects_item_tier_shares=False`).
    """
    stage1 = chess_tier_probs(pool, shop_level, include_diy=diy_affects_item_tier_shares)
    if sum(stage1.values()) <= 0.0:
        # Fallback when chess pool <= L is completely empty: uniform over 1..L
        stage1 = {t: (1.0 / shop_level if t <= shop_level else 0.0) for t in ALL_LEVELS}

    out = {t: 0.0 for t in ALL_LEVELS}
    for rolled_t, prob in stage1.items():
        if prob <= 0.0:
            continue
        chosen = None
        for cand in range(rolled_t, 0, -1):
            if pool.eligible_items_by_tier[cand]:
                chosen = cand
                break
        if chosen is None:
            for cand in range(rolled_t + 1, 7):
                if pool.eligible_items_by_tier[cand]:
                    chosen = cand
                    break
        if chosen is not None:
            out[chosen] += prob
    return out


def chess_card_probs(pool: PoolState, shop_level: int, *, include_diy: bool = True) -> dict[str, float]:
    entries = pool.chess_entries_at_level(shop_level, include_diy=include_diy)
    total = sum(left for _, left, _ in entries)
    if total <= 0:
        return {}
    return {cid: left / total for cid, left, _ in entries}


def item_card_probs(
    pool: PoolState,
    shop_level: int,
    *,
    diy_affects_item_tier_shares: bool = False,
) -> dict[str, float]:
    t_probs = item_tier_probs(
        pool, shop_level, diy_affects_item_tier_shares=diy_affects_item_tier_shares
    )
    out: dict[str, float] = {}
    for t, p_t in t_probs.items():
        items = pool.eligible_items_by_tier[t]
        if p_t > 0.0 and items:
            p_each = p_t / len(items)
            for iid in items:
                out[iid] = p_each
    return out


def _poly1d_mul(a: list[float], b: list[float], max_deg: int) -> list[float]:
    out = [0.0] * (max_deg + 1)
    for i, ai in enumerate(a):
        if ai == 0.0:
            continue
        lim = max_deg - i
        for j in range(min(len(b) - 1, lim) + 1):
            bj = b[j]
            if bj != 0.0:
                out[i + j] += ai * bj
    return out


def _elementary_symmetric(values: Sequence[float], k: int) -> float:
    """Exact k-th elementary symmetric polynomial e_k(values), grouping identical values."""
    counts = Counter(v for v in values if v != 0.0)
    dp = [0.0] * (k + 1)
    dp[0] = 1.0
    for v, m in counts.items():
        # Multiply by (1 + v*x)^m truncated to degree k
        lim = min(m, k)
        factor = [math.comb(m, r) * (v**r) for r in range(lim + 1)]
        dp = _poly1d_mul(dp, factor, k)
    return dp[k]


def _poly2d_mul(
    a: list[list[float]], b: list[list[float]], k1: int, k2: int
) -> list[list[float]]:
    out = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
    for i1 in range(k1 + 1):
        ai1 = a[i1]
        for j1 in range(k2 + 1):
            v = ai1[j1]
            if v == 0.0:
                continue
            lim_i = k1 - i1
            lim_j = k2 - j1
            for i2 in range(lim_i + 1):
                bi2 = b[i2]
                out_row = out[i1 + i2]
                for j2 in range(lim_j + 1):
                    bv = bi2[j2]
                    if bv != 0.0:
                        out_row[j1 + j2] += v * bv
    return out


def _poly2d_pow(base: list[list[float]], exp: int, k1: int, k2: int) -> list[list[float]]:
    res = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
    res[0][0] = 1.0
    cur = base
    n = exp
    while n > 0:
        if n & 1:
            res = _poly2d_mul(res, cur, k1, k2)
        n >>= 1
        if n > 0:
            cur = _poly2d_mul(cur, cur, k1, k2)
    return res


def _egf_disjoint_prob_iid(probs: Sequence[float], k1: int, k2: int) -> float:
    """Exact P(set(A) intersect set(B) == empty) for A ~ Mult(k1, p), B ~ Mult(k2, p) independent.

    Uses the 2D EGF product: prod_i (exp(p_i x) + exp(p_i y) - 1), grouping identical probabilities
    via binary exponentiation so runtime depends only on the number of distinct tiers (<=6).
    """
    fact = [math.factorial(i) for i in range(max(k1, k2) + 1)]
    counts = Counter(p for p in probs if p > 0.0)
    dp = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
    dp[0][0] = 1.0
    for p, m in counts.items():
        base = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
        base[0][0] = 1.0
        for a in range(1, k1 + 1):
            base[a][0] = (p**a) / fact[a]
        for b in range(1, k2 + 1):
            base[0][b] = (p**b) / fact[b]
        dp = _poly2d_mul(dp, _poly2d_pow(base, m, k1, k2), k1, k2)
    return min(1.0, max(0.0, dp[k1][k2] * fact[k1] * fact[k2]))


def _egf_disjoint_prob_hypergeom(copies: Sequence[int], k1: int, k2: int) -> float:
    """Exact P(set(A) intersect set(B) == empty) for two independent without-replacement copy draws."""
    n = sum(copies)
    if n < max(k1, k2):
        return 0.0
    denom = float(math.comb(n, k1)) * float(math.comb(n, k2))
    counts = Counter(c for c in copies if c > 0)
    dp = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
    dp[0][0] = 1.0
    for c, m in counts.items():
        base = [[0.0] * (k2 + 1) for _ in range(k1 + 1)]
        base[0][0] = 1.0
        for a in range(1, min(c, k1) + 1):
            base[a][0] = float(math.comb(c, a))
        for b in range(1, min(c, k2) + 1):
            base[0][b] = float(math.comb(c, b))
        dp = _poly2d_mul(dp, _poly2d_pow(base, m, k1, k2), k1, k2)
    return min(1.0, max(0.0, dp[k1][k2] / denom))


def _expected_min_iid_binomial(k: int, p: float) -> float:
    """Exact E[min(X, Y)] for X, Y ~ Binomial(k, p) independent."""
    pmf = [math.comb(k, r) * (p**r) * ((1.0 - p) ** (k - r)) for r in range(k + 1)]
    # E[min(X, Y)] = sum_{m=1..k} P(X >= m)^2
    tail = 0.0
    acc = 0.0
    for r in range(k, 0, -1):
        tail += pmf[r]
        acc += tail * tail
    return acc


def _expected_min_iid_hypergeom(n: int, c: int, k: int) -> float:
    """Exact E[min(X, Y)] for X, Y ~ Hypergeometric(N=n, K=c, n_draws=k) independent."""
    denom = float(math.comb(n, k))
    max_r = min(c, k)
    pmf = [0.0] * (k + 1)
    for r in range(max_r + 1):
        if n - c >= k - r:
            pmf[r] = (math.comb(c, r) * math.comb(n - c, k - r)) / denom
    tail = 0.0
    acc = 0.0
    for r in range(k, 0, -1):
        tail += pmf[r]
        acc += tail * tail
    return acc


def within_page_duplicate_metrics(copies: Sequence[int], k_slots: int) -> dict:
    """Exact within-page duplicate statistics across `k_slots` chess slots.

    Returns BOTH:
      - `iid_with_replacement`: exact current simulator behavior (pool.js / coop4_prep.cpp),
        where shop displays do NOT reserve copies so slots are rolled i.i.d.
      - `hypergeometric_copy_draw`: exact without-replacement copy draw (if displaying a card
        temporarily removed 1 copy during that page's roll).
    """
    pos = [c for c in copies if c > 0]
    n = sum(pos)
    if n <= 0 or k_slots <= 0:
        empty = {
            "p_any_duplicate": 0.0,
            "slot_pair_match_prob": 0.0,
            "expected_duplicate_pairs": 0.0,
            "expected_distinct_cards": 0.0,
            "expected_excess_copies": 0.0,
        }
        return {"k_slots": k_slots, "total_copies": n, "iid_with_replacement": empty, "hypergeometric_copy_draw": empty}

    probs = [c / n for c in pos]
    fact_k = math.factorial(k_slots)
    pairs_n = math.comb(k_slots, 2)

    # 1. Exact i.i.d. with-replacement (current simulator)
    p_all_distinct_iid = fact_k * _elementary_symmetric(probs, k_slots)
    p_any_dup_iid = min(1.0, max(0.0, 1.0 - p_all_distinct_iid))
    pair_iid = sum(p * p for p in probs)
    exp_distinct_iid = sum(1.0 - (1.0 - p) ** k_slots for p in probs)

    # 2. Exact hypergeometric without-replacement copy draw
    if n >= k_slots:
        falling = math.perm(n, k_slots)
        # Scale each c by 1/N inside e_k to avoid float overflow, then adjust by N^k / perm(N, k)
        e_k_scaled = _elementary_symmetric(probs, k_slots)
        # P(all k distinct) = k! * e_k(c) / perm(N, k) = k! * e_k(p) * (N^k / perm(N, k))
        scale = 1.0
        for r in range(k_slots):
            scale *= n / (n - r)
        p_all_distinct_hyp = fact_k * e_k_scaled * scale
        p_any_dup_hyp = min(1.0, max(0.0, 1.0 - p_all_distinct_hyp))
        pair_hyp = sum(c * (c - 1) for c in pos) / (n * (n - 1)) if n >= 2 else 0.0
        denom_comb = math.comb(n, k_slots)
        exp_distinct_hyp = sum(
            1.0 - (math.comb(n - c, k_slots) / denom_comb if n - c >= k_slots else 0.0)
            for c in pos
        )
    else:
        p_any_dup_hyp = 1.0
        pair_hyp = 0.0
        exp_distinct_hyp = float(len(pos))

    return {
        "k_slots": k_slots,
        "total_copies": n,
        "iid_with_replacement": {
            "p_any_duplicate": p_any_dup_iid,
            "slot_pair_match_prob": pair_iid,
            "expected_duplicate_pairs": pairs_n * pair_iid,
            "expected_distinct_cards": exp_distinct_iid,
            "expected_excess_copies": k_slots - exp_distinct_iid,
        },
        "hypergeometric_copy_draw": {
            "p_any_duplicate": p_any_dup_hyp,
            "slot_pair_match_prob": pair_hyp,
            "expected_duplicate_pairs": pairs_n * pair_hyp,
            "expected_distinct_cards": exp_distinct_hyp,
            "expected_excess_copies": k_slots - exp_distinct_hyp,
        },
    }


def consecutive_refresh_overlap_metrics(
    copies: Sequence[int],
    k_slots: int,
    item_probs: Mapping[str, float] | None = None,
) -> dict:
    """Exact consecutive-refresh exact-card overlap statistics between two independent rolls."""
    pos = [c for c in copies if c > 0]
    n = sum(pos)
    item_repeat = sum(q * q for q in (item_probs or {}).values())
    if n <= 0 or k_slots <= 0:
        return {
            "k_slots": k_slots,
            "iid_with_replacement": {},
            "hypergeometric_copy_draw": {},
            "item_slot_exact_repeat_prob": item_repeat,
        }

    probs = [c / n for c in pos]
    hhi = sum(p * p for p in probs)

    # i.i.d. with-replacement pages (current simulator)
    p_disjoint_iid = _egf_disjoint_prob_iid(probs, k_slots, k_slots)
    exp_shared_unique_iid = sum((1.0 - (1.0 - p) ** k_slots) ** 2 for p in probs)
    exp_multiset_iid = sum(_expected_min_iid_binomial(k_slots, p) for p in probs)

    # hypergeometric copy-without-replacement pages (two independent pages from same pool state)
    if n >= k_slots:
        p_disjoint_hyp = _egf_disjoint_prob_hypergeom(pos, k_slots, k_slots)
        denom_comb = math.comb(n, k_slots)
        exp_shared_unique_hyp = sum(
            (1.0 - (math.comb(n - c, k_slots) / denom_comb if n - c >= k_slots else 0.0)) ** 2
            for c in pos
        )
        exp_multiset_hyp = sum(_expected_min_iid_hypergeom(n, c, k_slots) for c in pos)
    else:
        p_disjoint_hyp = 0.0
        exp_shared_unique_hyp = float(len(pos))
        exp_multiset_hyp = float(k_slots)

    return {
        "k_slots": k_slots,
        "iid_with_replacement": {
            "p_any_card_overlap": 1.0 - p_disjoint_iid,
            "expected_shared_unique_cards": exp_shared_unique_iid,
            "expected_multiset_overlap": exp_multiset_iid,
            "expected_matching_slot_pairs": (k_slots * k_slots) * hhi,
            "single_slot_match_prob": hhi,
        },
        "hypergeometric_copy_draw": {
            "p_any_card_overlap": 1.0 - p_disjoint_hyp,
            "expected_shared_unique_cards": exp_shared_unique_hyp,
            "expected_multiset_overlap": exp_multiset_hyp,
            "expected_matching_slot_pairs": (k_slots * k_slots) * hhi,
            "single_slot_match_prob": hhi,
        },
        "item_slot_exact_repeat_prob": item_repeat,
    }


def _uniformity_stats(weights: Sequence[float]) -> dict:
    pos = [w for w in weights if w > 0.0]
    m = len(pos)
    if m == 0:
        return {
            "n_eligible": 0,
            "uniform_prob": 0.0,
            "min_prob": 0.0,
            "max_prob": 0.0,
            "max_over_min": 0.0,
            "hhi": 0.0,
            "entropy_bits": 0.0,
            "max_entropy_bits": 0.0,
            "is_exact_uniform": True,
        }
    total = sum(pos)
    ps = [w / total for w in pos]
    p_min = min(ps)
    p_max = max(ps)
    hhi = sum(p * p for p in ps)
    ent = -sum(p * math.log2(p) for p in ps)
    return {
        "n_eligible": m,
        "uniform_prob": 1.0 / m,
        "min_prob": p_min,
        "max_prob": p_max,
        "max_over_min": p_max / p_min,
        "hhi": hhi,
        "entropy_bits": ent,
        "max_entropy_bits": math.log2(m),
        "is_exact_uniform": (p_max - p_min) <= 1e-12,
    }


def within_tier_uniformity_metrics(pool: PoolState, shop_level: int) -> dict:
    """Exact within-tier uniformity across eligible operators and items at `shop_level`."""
    entries = pool.chess_entries_at_level(shop_level, include_diy=True)
    chess_by_tier: dict[int, list[int]] = {t: [] for t in range(1, shop_level + 1)}
    for _, left, t in entries:
        chess_by_tier[t].append(left)

    chess_u = {}
    for t in range(1, shop_level + 1):
        st = _uniformity_stats(chess_by_tier[t])
        st["total_copies"] = sum(chess_by_tier[t])
        chess_u[t] = st

    item_u = {}
    for t in range(1, shop_level + 1):
        m = len(pool.eligible_items_by_tier[t])
        item_u[t] = _uniformity_stats([1.0] * m)

    return {"chess": chess_u, "items": item_u}


def compute_baseline(
    spec: dict,
    *,
    banned_core_bonds: Iterable[str] | None = None,
    active_core_bonds: Iterable[str] | None = None,
    banned_addon_bonds: Iterable[str] | None = None,
    active_addon_bonds: Iterable[str] | None = None,
    num_diy_t5: int = 0,
    num_diy_t6: int = 0,
    diy_copies_t5: int | None = None,
    diy_copies_t6: int | None = None,
    diy_affects_item_tier_shares: bool = False,
    held_chess_copies: Mapping[str, int] | None = None,
    held_item_copies: Mapping[str, int] | None = None,
    levels: Sequence[int] = ALL_LEVELS,
) -> dict:
    """Compute complete theoretical baseline distributions for a concrete match configuration."""
    pool = build_pool_state(
        spec,
        banned_core_bonds=banned_core_bonds,
        active_core_bonds=active_core_bonds,
        banned_addon_bonds=banned_addon_bonds,
        active_addon_bonds=active_addon_bonds,
        num_diy_t5=num_diy_t5,
        num_diy_t6=num_diy_t6,
        diy_copies_t5=diy_copies_t5,
        diy_copies_t6=diy_copies_t6,
        held_chess_copies=held_chess_copies,
        held_item_copies=held_item_copies,
    )

    by_level: dict[int, dict] = {}
    for lv in levels:
        k_chess, k_item = pool.shop_slots[lv]
        entries = pool.chess_entries_at_level(lv, include_diy=True)
        copies = [left for _, left, _ in entries]
        c_tier = chess_tier_probs(pool, lv, include_diy=True)
        i_tier = item_tier_probs(
            pool, lv, diy_affects_item_tier_shares=diy_affects_item_tier_shares
        )
        i_card_p = item_card_probs(
            pool, lv, diy_affects_item_tier_shares=diy_affects_item_tier_shares
        )
        by_level[lv] = {
            "shop_level": lv,
            "k_chess_slots": k_chess,
            "k_item_slots": k_item,
            "n_eligible_chess_cards": len(entries),
            "total_eligible_chess_copies": sum(copies),
            "chess_tier_probs": c_tier,
            "item_tier_probs": i_tier,
            "within_page_duplicates": within_page_duplicate_metrics(copies, k_chess),
            "consecutive_refresh_overlap": consecutive_refresh_overlap_metrics(
                copies, k_chess, i_card_p
            ),
            "within_tier_uniformity": within_tier_uniformity_metrics(pool, lv),
        }

    return {
        "config": {
            "banned_core_bonds": sorted(pool.banned_core_bonds),
            "banned_addon_bonds": sorted(pool.banned_addon_bonds),
            "n_banned_chess": len(pool.banned_chess_ids),
            "n_active_shared_chess": len(pool.shared_chess_copies),
            "num_diy_t5": num_diy_t5,
            "num_diy_t6": num_diy_t6,
            "diy_affects_item_tier_shares": diy_affects_item_tier_shares,
        },
        "levels": by_level,
    }


def _enumerate_tier_count_distribution(
    spec: dict,
    *,
    fixed_banned_core: frozenset[str] | None = None,
) -> dict[tuple[int, int, int, int, int, int], int]:
    """Exact multiplicity map of surviving shared-chess tier count 6-tuples across Abyss ban draws.

    - If `fixed_banned_core` is None: enumerates ALL C(10,5) * C(11,5) = 116,424 uniform Abyss draws.
    - If `fixed_banned_core` is given: enumerates ALL C(11,5) = 462 uniform addon ban draws
      conditioned on that fixed core ban set.
    """
    core_bond_ids = frozenset(b["bondId"] for b in spec["bonds"] if b["isCore"])
    drawable_core = tuple(spec["ban_rules"]["drawableCoreBonds"])
    drawable_addon = tuple(spec["ban_rules"]["drawableAddonBonds"])
    static_off = frozenset(spec["ban_rules"].get("staticInactiveBondsInAbyss", ()))
    n_core = int(spec["ban_rules"]["coreBanCount"])
    n_addon = int(spec["ban_rules"]["addonBanCount"])

    normal_chess = [c for c in spec["chess_catalog"] if c["inNormalShopPool"]]
    core_cards = [c for c in normal_chess if any(b in core_bond_ids for b in c["bonds"])]
    coreless_cards = [c for c in normal_chess if not any(b in core_bond_ids for b in c["bonds"])]

    core_combos = (
        [fixed_banned_core]
        if fixed_banned_core is not None
        else [frozenset(combo) for combo in itertools.combinations(drawable_core, n_core)]
    )
    core_dist: Counter[tuple[int, ...]] = Counter()
    for b_core in core_combos:
        off = b_core | static_off
        counts = [0] * 6
        for c in core_cards:
            if not card_is_banned_regulation(c["bonds"], off, core_bond_ids):
                counts[int(c["tier"]) - 1] += 1
        core_dist[tuple(counts)] += 1

    addon_dist: Counter[tuple[int, ...]] = Counter()
    for combo in itertools.combinations(drawable_addon, n_addon):
        off = frozenset(combo) | static_off
        counts = [0] * 6
        for c in coreless_cards:
            if not card_is_banned_regulation(c["bonds"], off, core_bond_ids):
                counts[int(c["tier"]) - 1] += 1
        addon_dist[tuple(counts)] += 1

    joint: Counter[tuple[int, int, int, int, int, int]] = Counter()
    for c_tup, c_mult in core_dist.items():
        for a_tup, a_mult in addon_dist.items():
            tot = tuple(c_tup[i] + a_tup[i] for i in range(6))
            joint[tot] += c_mult * a_mult  # type: ignore[index]
    return dict(joint)


def compute_abyss_ban_expectation(
    spec: dict,
    *,
    fixed_banned_core: Iterable[str] | None = None,
    fixed_active_core: Iterable[str] | None = None,
    num_diy_t5: int = 0,
    num_diy_t6: int = 0,
    diy_copies_t5: int | None = None,
    diy_copies_t6: int | None = None,
    diy_affects_item_tier_shares: bool = False,
    levels: Sequence[int] = ALL_LEVELS,
) -> dict:
    """Exact mean, min, and max of all baseline metrics over uniform Abyss ban draws.

    Because fresh pools have identical copies per card within each tier (`poolCopiesOverrides == {}`),
    all baseline metrics depend solely on the 6-tuple of surviving cards per tier, making exact
    enumeration over all 116,424 Abyss ban configurations (or 462 addon draws for fixed core bans)
    both mathematically exact and instantaneous.
    """
    if fixed_banned_core is not None and fixed_active_core is not None:
        raise ValueError("Pass at most one of fixed_banned_core or fixed_active_core.")
    fixed_core: frozenset[str] | None = None
    if fixed_banned_core is not None or fixed_active_core is not None:
        fixed_core, _, _ = resolve_banned_bonds(
            spec,
            banned_core_bonds=fixed_banned_core,
            active_core_bonds=fixed_active_core,
        )

    pool_caps = {int(k): int(v) for k, v in spec["pool_copies_multi"].items()}
    c_diy5 = pool_caps[5] if diy_copies_t5 is None else int(diy_copies_t5)
    c_diy6 = pool_caps[6] if diy_copies_t6 is None else int(diy_copies_t6)
    slots_cfg = spec["shop_slots_by_level"]["slots"]
    shop_slots = {int(lv): (int(v["chess"]), int(v["item"])) for lv, v in slots_cfg.items()}
    item_counts = {
        int(t): int(cnt) for t, cnt in spec["meta"]["normalItemCountByTier"].items()
    }

    dist = _enumerate_tier_count_distribution(spec, fixed_banned_core=fixed_core)
    total_draws = sum(dist.values())

    levels_out: dict[int, dict] = {}
    for lv in levels:
        k_chess, k_item = shop_slots[lv]
        mean_chess_t = {t: 0.0 for t in ALL_LEVELS}
        min_chess_t = {t: 1.0 for t in ALL_LEVELS}
        max_chess_t = {t: 0.0 for t in ALL_LEVELS}
        mean_item_t = {t: 0.0 for t in ALL_LEVELS}

        # Collapse 6-tuples to lv-prefix tuples since tiers > lv do not enter shop level lv
        prefix_dist: Counter[tuple[int, ...]] = Counter()
        for counts, mult in dist.items():
            prefix_dist[counts[:lv]] += mult

        scalar_acc: dict[str, float] = Counter()  # type: ignore[assignment]
        for counts, mult in prefix_dist.items():
            w = mult / total_draws
            shared_by_t = {t: (counts[t - 1] * pool_caps[t] if t <= lv else 0) for t in ALL_LEVELS}
            chess_by_t = dict(shared_by_t)
            if lv >= 5 and num_diy_t5 > 0:
                chess_by_t[5] += num_diy_t5 * c_diy5
            if lv >= 6 and num_diy_t6 > 0:
                chess_by_t[6] += num_diy_t6 * c_diy6

            tot_chess = sum(chess_by_t[t] for t in range(1, lv + 1))
            tot_item_base = (
                tot_chess
                if diy_affects_item_tier_shares
                else sum(shared_by_t[t] for t in range(1, lv + 1))
            )

            for t in ALL_LEVELS:
                p_c = (chess_by_t[t] / tot_chess) if (t <= lv and tot_chess > 0) else 0.0
                mean_chess_t[t] += w * p_c
                if p_c < min_chess_t[t]:
                    min_chess_t[t] = p_c
                if p_c > max_chess_t[t]:
                    max_chess_t[t] = p_c

                base_t = chess_by_t[t] if diy_affects_item_tier_shares else shared_by_t[t]
                p_i = (base_t / tot_item_base) if (t <= lv and tot_item_base > 0) else 0.0
                mean_item_t[t] += w * p_i

            copies_vec: list[int] = []
            for t in range(1, lv + 1):
                copies_vec.extend([pool_caps[t]] * counts[t - 1])
            if lv >= 5 and num_diy_t5 > 0:
                copies_vec.extend([c_diy5] * num_diy_t5)
            if lv >= 6 and num_diy_t6 > 0:
                copies_vec.extend([c_diy6] * num_diy_t6)

            dup = within_page_duplicate_metrics(copies_vec, k_chess)
            item_repeat = sum(
                ((chess_by_t[t] if diy_affects_item_tier_shares else shared_by_t[t]) / tot_item_base) ** 2
                / item_counts[t]
                for t in range(1, lv + 1)
                if item_counts[t] > 0 and tot_item_base > 0
            )
            ov = consecutive_refresh_overlap_metrics(copies_vec, k_chess, None)

            scalar_acc["mean_eligible_cards"] += w * len(copies_vec)
            scalar_acc["mean_total_copies"] += w * sum(copies_vec)
            scalar_acc["iid_p_any_dup"] += w * dup["iid_with_replacement"]["p_any_duplicate"]
            scalar_acc["iid_exp_dup_pairs"] += w * dup["iid_with_replacement"]["expected_duplicate_pairs"]
            scalar_acc["iid_exp_excess_copies"] += w * dup["iid_with_replacement"]["expected_excess_copies"]
            scalar_acc["hyp_p_any_dup"] += w * dup["hypergeometric_copy_draw"]["p_any_duplicate"]
            scalar_acc["hyp_exp_dup_pairs"] += w * dup["hypergeometric_copy_draw"]["expected_duplicate_pairs"]
            scalar_acc["hyp_exp_excess_copies"] += w * dup["hypergeometric_copy_draw"]["expected_excess_copies"]
            scalar_acc["iid_consec_p_any_overlap"] += w * ov["iid_with_replacement"]["p_any_card_overlap"]
            scalar_acc["iid_consec_exp_shared_unique"] += w * ov["iid_with_replacement"]["expected_shared_unique_cards"]
            scalar_acc["iid_consec_exp_multiset_overlap"] += w * ov["iid_with_replacement"]["expected_multiset_overlap"]
            scalar_acc["hyp_consec_p_any_overlap"] += w * ov["hypergeometric_copy_draw"]["p_any_card_overlap"]
            scalar_acc["hyp_consec_exp_shared_unique"] += w * ov["hypergeometric_copy_draw"]["expected_shared_unique_cards"]
            scalar_acc["item_consec_exact_repeat_prob"] += w * item_repeat

        levels_out[lv] = {
            "shop_level": lv,
            "k_chess_slots": k_chess,
            "k_item_slots": k_item,
            "mean_eligible_cards": scalar_acc["mean_eligible_cards"],
            "mean_total_copies": scalar_acc["mean_total_copies"],
            "chess_tier_probs_mean": mean_chess_t,
            "chess_tier_probs_min": min_chess_t,
            "chess_tier_probs_max": max_chess_t,
            "item_tier_probs_mean": mean_item_t,
            "within_page_duplicates_mean": {
                "iid_with_replacement": {
                    "p_any_duplicate": scalar_acc["iid_p_any_dup"],
                    "expected_duplicate_pairs": scalar_acc["iid_exp_dup_pairs"],
                    "expected_excess_copies": scalar_acc["iid_exp_excess_copies"],
                },
                "hypergeometric_copy_draw": {
                    "p_any_duplicate": scalar_acc["hyp_p_any_dup"],
                    "expected_duplicate_pairs": scalar_acc["hyp_exp_dup_pairs"],
                    "expected_excess_copies": scalar_acc["hyp_exp_excess_copies"],
                },
            },
            "consecutive_refresh_overlap_mean": {
                "iid_with_replacement": {
                    "p_any_card_overlap": scalar_acc["iid_consec_p_any_overlap"],
                    "expected_shared_unique_cards": scalar_acc["iid_consec_exp_shared_unique"],
                    "expected_multiset_overlap": scalar_acc["iid_consec_exp_multiset_overlap"],
                },
                "hypergeometric_copy_draw": {
                    "p_any_card_overlap": scalar_acc["hyp_consec_p_any_overlap"],
                    "expected_shared_unique_cards": scalar_acc["hyp_consec_exp_shared_unique"],
                },
                "item_slot_exact_repeat_prob": scalar_acc["item_consec_exact_repeat_prob"],
            },
        }

    return {
        "total_ban_configurations_enumerated": total_draws,
        "distinct_tier_count_tuples": len(dist),
        "fixed_banned_core": sorted(fixed_core) if fixed_core is not None else None,
        "num_diy_t5": num_diy_t5,
        "num_diy_t6": num_diy_t6,
        "diy_affects_item_tier_shares": diy_affects_item_tier_shares,
        "levels": levels_out,
    }


def _format_tier_table(title: str, levels_dict: dict[int, dict], prob_key: str) -> str:
    lines = [
        f"\n=== {title} ===",
        "Lv | Slots | Cards | Copies |     T1 |     T2 |     T3 |     T4 |     T5 |     T6 | Dup(iid) | Dup(hyp) | Ov1(iid) | E[sh](iid) | ItemRep",
        "---+-------+-------+--------+--------+--------+--------+--------+--------+--------+----------+----------+----------+------------+--------",
    ]
    for lv in ALL_LEVELS:
        row = levels_dict[lv]
        tp = row[prob_key]
        k = row["k_chess_slots"]
        n_cards = row.get("n_eligible_chess_cards", row.get("mean_eligible_cards", 0.0))
        n_copies = row.get("total_eligible_chess_copies", row.get("mean_total_copies", 0.0))
        dup = row.get("within_page_duplicates", row.get("within_page_duplicates_mean"))
        ov = row.get("consecutive_refresh_overlap", row.get("consecutive_refresh_overlap_mean"))
        lines.append(
            f"L{lv} | {k}c+1i | {n_cards:5.1f} | {n_copies:6.1f} | "
            f"{tp[1]*100:5.2f}% | {tp[2]*100:5.2f}% | {tp[3]*100:5.2f}% | "
            f"{tp[4]*100:5.2f}% | {tp[5]*100:5.2f}% | {tp[6]*100:5.2f}% | "
            f"{dup['iid_with_replacement']['p_any_duplicate']*100:7.2f}% | "
            f"{dup['hypergeometric_copy_draw']['p_any_duplicate']*100:7.2f}% | "
            f"{ov['iid_with_replacement']['p_any_card_overlap']*100:7.2f}% | "
            f"{ov['iid_with_replacement']['expected_shared_unique_cards']:10.4f} | "
            f"{ov['item_slot_exact_repeat_prob']*100:6.2f}%"
        )
    return "\n".join(lines)


def _run_monte_carlo_verification(spec: dict, n_trials: int = 40_000) -> None:
    """Verify exact analytical formulas against seeded Monte Carlo draws."""
    import random

    rng = random.Random(20261208)
    b_core = ["yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip"]
    b_addon = ["preciShip", "swiftShip", "skillfulShip", "steadShip", "deputShip"]
    pool = build_pool_state(
        spec, banned_core_bonds=b_core, banned_addon_bonds=b_addon, num_diy_t5=2, num_diy_t6=2
    )
    baseline = compute_baseline(
        spec, banned_core_bonds=b_core, banned_addon_bonds=b_addon, num_diy_t5=2, num_diy_t6=2
    )

    for lv in (1, 3, 6):
        lv_res = baseline["levels"][lv]
        k = lv_res["k_chess_slots"]
        entries = pool.chess_entries_at_level(lv, include_diy=True)
        # Build flat copy urn for exact hypergeometric & i.i.d. sampling
        urn: list[str] = []
        for cid, left, _ in entries:
            urn.extend([cid] * left)
        n = len(urn)

        iid_dup = 0
        iid_ov = 0
        iid_sh_sum = 0
        iid_ms_sum = 0
        hyp_dup = 0
        hyp_ov = 0
        hyp_sh_sum = 0

        for _ in range(n_trials):
            a_iid = [urn[rng.randrange(n)] for _ in range(k)]
            b_iid = [urn[rng.randrange(n)] for _ in range(k)]
            sa, sb = set(a_iid), set(b_iid)
            if len(sa) < k:
                iid_dup += 1
            inter = sa & sb
            if inter:
                iid_ov += 1
            iid_sh_sum += len(inter)
            ca, cb = Counter(a_iid), Counter(b_iid)
            iid_ms_sum += sum(min(ca[x], cb[x]) for x in inter)

            a_hyp = rng.sample(urn, k)
            b_hyp = rng.sample(urn, k)
            sah, sbh = set(a_hyp), set(b_hyp)
            if len(sah) < k:
                hyp_dup += 1
            inter_h = sah & sbh
            if inter_h:
                hyp_ov += 1
            hyp_sh_sum += len(inter_h)

        checks = [
            (f"L{lv} iid p_any_dup", iid_dup / n_trials, lv_res["within_page_duplicates"]["iid_with_replacement"]["p_any_duplicate"]),
            (f"L{lv} hyp p_any_dup", hyp_dup / n_trials, lv_res["within_page_duplicates"]["hypergeometric_copy_draw"]["p_any_duplicate"]),
            (f"L{lv} iid p_any_ov", iid_ov / n_trials, lv_res["consecutive_refresh_overlap"]["iid_with_replacement"]["p_any_card_overlap"]),
            (f"L{lv} hyp p_any_ov", hyp_ov / n_trials, lv_res["consecutive_refresh_overlap"]["hypergeometric_copy_draw"]["p_any_card_overlap"]),
            (f"L{lv} iid E[shared]", iid_sh_sum / n_trials, lv_res["consecutive_refresh_overlap"]["iid_with_replacement"]["expected_shared_unique_cards"]),
            (f"L{lv} iid E[multiset]", iid_ms_sum / n_trials, lv_res["consecutive_refresh_overlap"]["iid_with_replacement"]["expected_multiset_overlap"]),
            (f"L{lv} hyp E[shared]", hyp_sh_sum / n_trials, lv_res["consecutive_refresh_overlap"]["hypergeometric_copy_draw"]["expected_shared_unique_cards"]),
        ]
        for label, emp, exact in checks:
            tol = 4.0 * max(0.0025, math.sqrt(max(exact * (1.0 - min(exact, 1.0)), 0.01) / n_trials))
            assert abs(emp - exact) <= tol, f"MC mismatch on {label}: emp={emp:.5f} vs exact={exact:.5f} (tol={tol:.5f})"
    print(f"[SELF-TEST] Monte Carlo verification passed ({n_trials:,} trials x 3 levels, all 21 checks within 4 SE).")


def main() -> None:
    spec = load_spec()
    _run_monte_carlo_verification(spec)

    b_zero_0 = compute_baseline(spec, num_diy_t5=0, num_diy_t6=0)
    b_zero_6 = compute_baseline(spec, num_diy_t5=6, num_diy_t6=6)
    e_abyss_0 = compute_abyss_ban_expectation(spec, num_diy_t5=0, num_diy_t6=0)
    e_abyss_2 = compute_abyss_ban_expectation(spec, num_diy_t5=2, num_diy_t6=2)
    e_abyss_6 = compute_abyss_ban_expectation(spec, num_diy_t5=6, num_diy_t6=6)

    print(_format_tier_table("0 Bans | 0+0 DIY (Full 142-card pool) — Chess Tier Probs", b_zero_0["levels"], "chess_tier_probs"))
    print(_format_tier_table("0 Bans | 6+6 DIY (142 + 12 DIY slots) — Chess Tier Probs", b_zero_6["levels"], "chess_tier_probs"))
    print(
        _format_tier_table(
            f"Typical Abyss Bans (Exact Mean over {e_abyss_0['total_ban_configurations_enumerated']:,} 5-core+5-addon draws) | 0+0 DIY (C++ RL Sim)",
            e_abyss_0["levels"],
            "chess_tier_probs_mean",
        )
    )
    print(
        _format_tier_table(
            f"Typical Abyss Bans (Exact Mean over {e_abyss_2['total_ban_configurations_enumerated']:,} draws) | 2+2 DIY (JS Personal Limit)",
            e_abyss_2["levels"],
            "chess_tier_probs_mean",
        )
    )
    print(
        _format_tier_table(
            f"Typical Abyss Bans (Exact Mean over {e_abyss_6['total_ban_configurations_enumerated']:,} draws) | 6+6 DIY (All 6+6 Slots)",
            e_abyss_6["levels"],
            "chess_tier_probs_mean",
        )
    )
    print(
        _format_tier_table(
            "Typical Abyss Bans | Item Tier Probs (Shared non-DIY chess tier shares; same across DIY)",
            e_abyss_0["levels"],
            "item_tier_probs_mean",
        )
    )

    # Also show Abyss ban sensitivity range (min..max across all 116,424 draws) at L6 (0+0 DIY)
    l6 = e_abyss_0["levels"][6]
    print("\n=== L6 Chess Tier Probability Min..Max Range across all 116,424 Abyss Ban Draws (0+0 DIY) ===")
    for t in ALL_LEVELS:
        print(
            f"  T{t}: mean={l6['chess_tier_probs_mean'][t]*100:5.2f}% "
            f"[{l6['chess_tier_probs_min'][t]*100:5.2f}% .. {l6['chess_tier_probs_max'][t]*100:5.2f}%]"
        )

    # Verify within-tier uniformity on fresh pool
    u6 = b_zero_0["levels"][6]["within_tier_uniformity"]
    print("\n=== Within-Tier Uniformity Sanity Check (0 Bans, L6, Fresh Pool) ===")
    for t in ALL_LEVELS:
        cu = u6["chess"][t]
        iu = u6["items"][t]
        assert cu["is_exact_uniform"] and iu["is_exact_uniform"]
        print(
            f"  T{t}: chess M={cu['n_eligible']:2d} (p={cu['uniform_prob']*100:5.2f}%, H={cu['entropy_bits']:.3f}b) | "
            f"items M={iu['n_eligible']:2d} (p={iu['uniform_prob']*100:5.2f}%, H={iu['entropy_bits']:.3f}b)"
        )


if __name__ == "__main__":
    main()
