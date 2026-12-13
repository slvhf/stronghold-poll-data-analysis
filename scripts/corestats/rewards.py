"""Within-match popup overlap and popup to ordinary shop overlap."""
from collections import defaultdict, Counter
from itertools import combinations
import pandas as pd


def reward_tests(pages, rewards):
    types = ("direct","inferred_time","combined")
    def buckets():
        return {k:pages.stats.zeros() for k in range(2,7)}
    pairs = {key:buckets() for key in (*types,"gap60","allow_identical")}
    links = {key:buckets() for key in types}
    aligned = defaultdict(list)
    shop, total = defaultdict(Counter),defaultdict(Counter)
    for i,j in zip(*(pages.cards>=0).nonzero()):
        m,r,t = pages.m[i],pages.rnd[i],pages.tiers[i,j]
        oid = pages.catalogue[pages.cards[i,j]]
        shop[m,r,t][oid] += 1
        total[m,t][oid] += 1
    episodes, recent = set(),{}
    reasons = Counter()
    sources = Counter()
    linked = Counter()
    offers = Counter()
    if not rewards.empty:
        w = rewards.sort_values(["video_id","ts_sec","reward_seq_in_match"])
        for row in w.itertuples(index=False):
            v,r,t,ts = row.video_id,row.true_round_seq,row.expected_tier,row.ts_sec
            key = row.round_alignment
            cards = frozenset((row.c0_op_id,row.c1_op_id,row.c2_op_id))
            if (not row.is_clean_3card_reward or t not in range(2,7) or len(cards)!=3 or
                    not all(str(c).startswith(("chess_char_","v31:chess_char_")) for c in cards)):
                reasons["invalid"] += 1
                continue
            if key not in types[:2] or not (0<r<10000) or (key=="inferred_time" and row.round<=0):
                reasons[str(key) if key not in types[:2] else "unassigned"] += 1
                continue
            ep = getattr(row,"reward_episode",None)
            if pd.notna(ep):
                duplicate = (v,ep) in episodes
                episodes.add((v,ep))
            else:
                group = v,r,row.shop_level,cards
                duplicate = ts-recent.get(group,-1e10)<=60
                recent[group] = ts
            if duplicate:
                reasons["duplicate"] += 1
                continue
            m = pages.stats.index[v]
            sources[key] += 1
            offers[key,t] += 1
            offers["combined",t] += 1
            aligned[m,t].append((ts,r,cards,key))
            here,all_rounds = shop[m,r,t],total[m,t]
            n,N = sum(here.values()),sum(all_rounds.values())
            if 0<n<N:
                y = sum(here[op] for op in cards)
                Y = sum(all_rounds[op] for op in cards)
                for mode in [key,"combined"]:
                    links[mode][t][m] += (y,n,Y-y,N-n)
                    linked[mode,t] += 1
    for (m,t), rows in aligned.items():
        for (ta,ra,a,u),(tb,rb,b,v) in combinations(rows,2):
            if tb-ta<30:
                continue
            i = 0 if ra==rb else 2
            inc = (len(a & b),3)
            pairs["allow_identical"][t][m,i:i+2] += inc
            if a==b:
                continue
            pairs["combined"][t][m,i:i+2] += inc
            if u==v:
                pairs[u][t][m,i:i+2] += inc
            if tb-ta>=60:
                pairs["gap60"][t][m,i:i+2] += inc
    sources["combined"] = sum(sources.values())
    out = dict(n_input=len(rewards),excluded=dict(reasons),
               scope=dict(eligible="3card",beacon_two_choice=dict(
                   denominator=None,estimate=None,reason="二选一信标奖励无正式分母，不作估计")))
    def contrast(z,kind,channel):
        result=pages.stats.stratified(z)
        tiers=result["per_stratum"]
        for tier,row in tiers.items():
            t=int(tier)
            row["offers_available"]=offers[channel,t]
            if kind=="shop":
                row["offers_with_both_sides"]=linked[channel,t]
            else:
                row["same_round_pairs"]=row["N1"]//3
                row["different_round_pairs"]=row["N2"]//3
        for field in ("hits1","hits2","N1","N2"):
            result["raw_"+field]=sum(row[field] for row in tiers.values())
            result["effective_"+field]=sum(row[field] for row in tiers.values() if row["weight"]>0)
        if kind=="shop":
            counts=[(row["offers_with_both_sides"],row["weight"]) for row in tiers.values()]
            result.update(linkable_offers=sum(n for n,_ in counts),
                          effective_offers=sum(n for n,w in counts if w>0))
        return result
    for key in types:
        out[key] = dict(n_offers=sources[key],same_vs_diff_round=contrast(pairs[key],"pairs",key),
                        shop_cross_link=contrast(links[key],"shop",key))
    for key in ("gap60","allow_identical"):
        out[key] = contrast(pairs[key],"pairs","combined")
    return out
