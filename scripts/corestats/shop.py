"""Shop-page contrasts on retained physical slots. No same-bond exclusions."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import ndtr

from .inference import adjust


class Pages:
    def __init__(self, rolls, draws, stats, bans):
        seq = "observed_refresh_seq" if "observed_refresh_seq" in rolls else "refresh_seq_in_match"
        r = self.r = rolls.sort_values(["video_id",seq]).reset_index(drop=True)
        if r.duplicated(["video_id", seq]).any():
            raise ValueError("Duplicate original sequence number")
        self.ids = r.video_id.to_numpy()
        self.m = r.video_id.map(stats.index).to_numpy(dtype=int)
        self.ban = r.video_id.isin(bans).to_numpy()
        self.seq = r[seq].to_numpy(dtype=int)
        self.level = r.shop_level.to_numpy(dtype=int)
        self.rnd = r.true_round_seq.to_numpy(dtype=int)
        self.stats = stats
        keys = ["video_id","clean_roll_id"]
        pos = pd.MultiIndex.from_frame(r[keys]).get_indexer(pd.MultiIndex.from_frame(draws[keys]))
        slot = draws.slot_idx.to_numpy(dtype=int)
        if ((pos < 0).any() or not np.isin(slot, range(5)).all() or
                draws.duplicated(keys+["slot_idx"]).any() or draws.op_id.isna().any()):
            raise ValueError("Unmatched, duplicate or invalid physical slot")
        op, self.catalogue = pd.factorize(draws.op_id, sort=True)
        self.cards = np.full((len(r),5), -1, np.int32)
        self.tiers = np.zeros((len(r),5), np.int8)
        self.cards[pos, slot] = op
        self.tiers[pos, slot] = draws.tier.to_numpy(dtype=int)
        self.size = (self.cards >= 0).sum(axis=1)
        self.good = self.size >= 3
        self.slot_i, self.slot_j = np.where(~np.eye(5,dtype=bool))
        self._pairs()

    def _pairs(self):
        # Enumerate page pairs once for the block reference, lag and transition contrasts.
        ids = np.flatnonzero(self.good)
        idx = self.r.iloc[ids].groupby(["video_id","shop_level"], sort=False).indices
        self.left, self.right = all_pairs(idx, ids)
        i,j = self.left, self.right
        self.lag = self.seq[j]-self.seq[i]
        self.dr = self.rnd[j]-self.rnd[i]
        self.same = self.dr == 0
        self.hits = np.zeros(len(i), np.int8)
        self.opps = np.zeros(len(i), np.int8)
        for s,t in zip(self.slot_i, self.slot_j):
            a,b = self.cards[i,s], self.cards[j,t]
            self.hits += (a >= 0) & (a == b)
            self.opps += (a >= 0) & (b >= 0)

    def profile(self, within, *, complement_only=False):
        i,j = self.left,self.right
        keys = ["video_id","shop_level"] + (["true_round_seq"] if within else [])
        g = self.r.groupby(keys, sort=False)
        grp = g.ngroup().to_numpy(dtype=int)
        keep = (grp[i] == grp[j]) & (np.bincount(grp[self.good],minlength=g.ngroups)[grp[i]] >= 3)
        # Both retained position and observed sequence must advance by k.
        rank = self.r[self.good].groupby(keys,sort=False).cumcount().reindex(self.r.index, fill_value=-1).to_numpy()
        ref = grp[i]
        def counts(selector, value):
            return np.bincount(ref[selector], weights=value[selector], minlength=g.ngroups)
        def summarize(eligible, hits, opps, name):
            den = counts(keep,opps)
            near = counts(eligible,opps)
            numerator = counts(keep,hits)
            if complement_only:
                # Same eligible near pairs and weights, but remove those pairs
                # from each block's reference. A gapped pair may be a control.
                numerator -= counts(eligible,hits)
                control_den = den-near
            else:
                control_den = den
            base = numerator/np.maximum(control_den,1)
            covered = (near > 0) & (near == den)
            four = covered & (np.bincount(grp[self.good],minlength=g.ngroups)==4)
            skip = eligible & covered[ref]
            chosen = eligible & ~skip
            idx = self.m[i[chosen]]
            n = opps[chosen]
            z = self.stats.reduce(idx,hits[chosen],n,n*base[ref[chosen]],n)
            out = self.stats.ratio(z)
            out.update(excluded_four_page_groups=int(four.sum()),excluded_four_page_weight=int(near[four].sum()),
                       lag=name, informative_blocks=int(((near>0)&~covered).sum()),
                       informative_page_pairs=int(chosen.sum()), excluded_page_pairs=int(skip.sum()),
                       excluded_all_pairs_blocks=int(covered.sum()), excluded_all_pairs_weight=int(near[covered].sum()),
                       obs_pct=out["rate1_pct"],null_pct=out["rate2_pct"],total_weight=out["N1"])
            if complement_only:
                informative = (near>0)&~covered
                out.update(raw_control_opportunities=int(control_den[informative].sum()),
                           raw_control_hits=int(numerator[informative].sum()),
                           raw_control_pairs=int((keep&~eligible&informative[ref]).sum()),
                           reference="complement_excluding_near")
            if not len(idx):
                out["error"] = "all_pairs_covered" if covered.any() else "no_eligible_pairs"
            return out
        ok = keep & (rank[j]-rank[i] == self.lag) & (self.lag >= 1)
        if complement_only:
            return summarize(ok & (self.lag<=3),self.hits,self.opps,"1–3")
        ans = {"lags":[summarize(ok & (self.lag==k),self.hits,self.opps,k) for k in range(1,11)]}
        for k in [3,10]:
            ans[f"pooled_lag_1_{k}"] = summarize(ok & (self.lag<=k), self.hits,self.opps,f"1–{k}")
        a,b = self.cards[i], self.cards[j]
        valid = (a>=0)&(b>=0)
        ans["same_slot_lag1_diagnostic"] = summarize(ok & (self.lag==1), ((a==b)&valid).sum(1),valid.sum(1),1)
        return ans

    def duplicate(self, slots, *, exclude=None):
        c = self.cards[:,:slots]
        n = (c>=0).sum(1)
        group = self.r.groupby(["video_id","shop_level"],sort=False).ngroup().to_numpy(dtype=int)
        valid = n>=3
        if exclude is not None:
            valid &= ~np.asarray(exclude, dtype=bool)
        ok = valid & (np.bincount(group[valid],minlength=len(self.r))[group]>=4)
        g = group[ok]
        r,s = np.where(c[ok]>=0)
        stride = max(1,len(self.catalogue))
        code,f = np.unique(g[r]*stride+c[ok][r,s],return_counts=True)
        tot = np.bincount(g,weights=n[ok])
        expected = np.bincount(code//stride,weights=f*(f-1))/np.maximum(1,tot*(tot-1))
        a,b = np.triu_indices(slots,k=1)
        hit = ((c[:,a]==c[:,b]) & (c[:,a]>=0)).sum(1)[ok]
        den = n[ok]*(n[ok]-1)//2
        return self.stats.ratio(self.stats.reduce(self.m[ok],hit,den,expected[g]*den,den))

    def binding(self, bans, gd):
        # CMH within matches. Both core-bond sharing and other pairs are kept.
        k = len(self.catalogue)
        obs,exp,var,n = np.zeros((4,k,k))
        lookup = {v:i for i,v in enumerate(self.catalogue)}
        for v,ix in self.r.groupby("video_id",sort=False).indices.items():
            if v not in bans:
                continue
            ix = ix[self.good[ix] & (self.level[ix]>=4)]
            N = len(ix)
            if N < 15:
                continue
            presence = np.zeros((N,k+1),dtype=float)
            presence[np.arange(N)[:,None],self.cards[ix]] = 1
            counts = presence.sum(0)
            active = sorted(lookup[c] for c in bans[v]["active_core_ops"] if c in lookup)
            cols = [j for j in active if 3<=counts[j]<N]
            if len(cols)<2:
                continue
            ii = np.ix_(cols,cols)
            z = presence[:,cols]
            f = counts[cols]
            obs[ii] += z.T @ z
            exp[ii] += np.outer(f,f)/N
            var[ii] += np.outer(f*(N-f),f*(N-f))/(N*N*(N-1))
            n[ii] += 1
        a,b = np.where(np.triu((n>=15)&(var>=5),k=1))
        z = (obs[a,b]-exp[a,b])/np.sqrt(var[a,b])
        pp,pt = ndtr(-z), 2*ndtr(-abs(z))
        qp,qt = adjust(pp),adjust(pt)
        def label(j):
            key = self.catalogue[j]
            return gd.get("visible_ops",{}).get(key,{}).get("name",key)
        return [dict(id_a=str(self.catalogue[a[h]]), id_b=str(self.catalogue[b[h]]),
                     op_a=label(a[h]), op_b=label(b[h]), n_matches=int(n[a[h],b[h]]),
                     observed=int(obs[a[h],b[h]]), expected=float(exp[a[h],b[h]]), z=float(z[h]),
                     p_pos=float(pp[h]), q_pos=qp[h], p_two=float(pt[h]), q_two=qt[h])
                for h in np.argsort(pp,kind="stable")]

    def rounds(self):
        i,j = self.left,self.right
        use = (self.lag>=1)&(self.lag<=3)&np.isin(self.dr,[0,1])
        def sums(mask):
            a,b = self.hits[mask],self.opps[mask]
            s = self.same[mask]
            return self.stats.reduce(self.m[i[mask]],a*s,b*s,a*~s,b*~s)
        def compare(mask):
            return self.stats.stratified({lv:sums(mask&(self.level[i]==lv)) for lv in range(1,7)})
        chosen = use & self.ban[i]
        joint = {(lag,lv):sums(chosen&(self.level[i]==lv)&(self.lag==lag))
                 for lag in range(1,4) for lv in range(1,7)}
        return dict(same_vs_next=compare(chosen), all_matches=compare(use),
                    joint_lag_level=self.stats.stratified(joint),
                    by_lag={f"lag_{k}":compare(chosen&(self.lag==k)) for k in range(1,4)},
                    matrix=self.matrix())

    def matrix(self):
        # Full within-round and adjacent-round pair sets, L5/6 physical slot 4 removed.
        ok = (self.size - ((self.level>=5)&(self.cards[:,4]>=0)))>=3
        use = ok[self.left] & ok[self.right] & np.isin(self.dr,[0,1])
        i,j,same = self.left[use],self.right[use],self.same[use]
        lev = self.level[i]
        sums = np.zeros((36*self.stats.m,4))
        for a,b in zip(self.slot_i,self.slot_j):
            tr = self.tiers[i,a]
            valid = (tr>0)&(tr<=lev)&(tr==self.tiers[j,b])
            if max(a,b)==4:
                valid &= lev<5
            hit = self.cards[i[valid],a] == self.cards[j[valid],b]
            side = same[valid]
            key = ((lev[valid]-1)*6+tr[valid]-1)*self.stats.m+self.m[i[valid]]
            for col,w in enumerate([side&hit,side,~side&hit,~side]):
                sums[:,col] += np.bincount(key,weights=w,minlength=len(sums))
        sums = self.matrix_counts = sums.reshape(6,6,self.stats.m,4)
        out,tests = {},[]
        for l in range(6):
            row = out[f"L{l+1}"] = {}
            for t in range(6):
                stat = self.stats.ratio(sums[l,t], paired=True,minimum=10,sides=30) if t<=l else None
                row[f"T{t+1}"] = stat
                if stat is not None:
                    tests.append(stat)
        for cell,p in zip(tests,adjust([z.get("p_two_sided",1.) for z in tests],holm=True)):
            if "p_two_sided" in cell:
                cell["p_holm"] = p
        return out


def all_pairs(groups, ids):
    cache = {}
    a,b = [np.array([],int)], [np.array([],int)]
    for indices in groups.values():
        n = len(indices)
        if n < 2:
            continue
        if n not in cache:
            cache[n] = np.triu_indices(n,1)
        x,y = cache[n]
        a.append(ids[indices[x]])
        b.append(ids[indices[y]])
    return np.concatenate(a),np.concatenate(b)
