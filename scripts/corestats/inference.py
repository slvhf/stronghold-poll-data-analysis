"""Two ratios per match, retaining dependence across strata within a source cluster."""
import numpy as np
from scipy.special import ndtr, log_ndtr


def adjust(p, holm=False):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    if holm:
        q = np.maximum.accumulate(ranked * np.arange(m, 0, -1))
    else:
        q = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(1, q[np.argsort(order)]).tolist()


class Inference:
    def __init__(self, matches):
        if matches.video_id.duplicated().any() or matches.cluster_id.isna().any():
            raise ValueError("Need one nonmissing cluster_id per unique video_id")
        self.index = {v: i for i, v in enumerate(matches.video_id)}
        self.m = len(matches)
        self.cluster, labels = np.unique(matches.cluster_id.astype(str), return_inverse=True)
        self.labels = labels
        self.g = len(self.cluster)

    def zeros(self):
        return np.zeros((self.m, 4))

    def reduce(self, idx, *columns):
        return np.column_stack([np.bincount(idx, weights=x, minlength=self.m) for x in columns])

    def ratio(self, z, *, paired=False, minimum=3, sides=1, details=False):
        if paired:
            z = z * ((z[:, 1] > 0) & (z[:, 3] > 0))[:, None]
        y, n, x, k = np.array([np.bincount(self.labels, weights=a, minlength=self.g) for a in z.T])
        used = (n + k) > 0
        g = int(used.sum())
        a, b = n.sum(), k.sum()
        out = dict(n_matches=int(((z[:, 1]+z[:, 3]) > 0).sum()), n_clusters=g,
                   hits1=float(y.sum()), N1=int(a), hits2=float(x.sum()), N2=int(b),
                   rate1_pct=float(100*y.sum()/a) if a else None,
                   rate2_pct=float(100*x.sum()/b) if b else None)
        if not a or not b:
            out["error"] = "empty_group"
            return out
        p, q = y.sum()/a, x.sum()/b
        influence = ((y-p*n)/a - (x-q*k)/b)*100
        out["diff_pp"] = float(100*(p-q))
        if (g < minimum or min(a, b) < sides or
                min(np.count_nonzero(n), np.count_nonzero(k)) < 3):
            out["error"] = "low_n"
            return out
        if details:
            out["_data"] = (influence, used, np.stack([y, n, x, k]))
            if not np.any(np.abs(influence) > 1e-13):
                out["error"] = "degenerate_variance"
            return out
        self._infer(out, used, influence, [(1., np.stack([y, n, x, k]))])
        return out

    def stratified(self, strata):
        per, valid = {}, []
        for key, z in strata.items():
            stat = self.ratio(z, sides=100, details=True)
            info = stat.pop("_data", None)
            stat["weight"] = 0.
            per[str(key)] = stat
            if "error" in stat:
                continue
            inf, used, counts = info
            se = float(np.linalg.norm(inf) * np.sqrt(used.sum()/(used.sum()-1)))
            stat["se_cluster_pp"] = se
            valid.append((se**-2, stat, inf, used, counts, z))
        if not valid:
            return dict(error="no_valid_strata", per_stratum=per)
        total = sum(r[0] for r in valid)
        for weight,stat,*_ in valid:
            stat["weight"] = float(weight/total)
        out = {"per_stratum": per, "n_strata": len(valid)}
        for key in ["diff_pp", "rate1_pct", "rate2_pct"]:
            out[key] = sum(w/total*s[key] for w,s,*_ in valid)
        for key in ["N1", "N2"]:
            out[key] = sum(s[key] for _,s,*_ in valid)
        out["n_matches"] = int(np.any(sum(r[-1] for r in valid)[:, [1,3]] > 0, axis=1).sum())
        used = np.any([r[3] for r in valid], axis=0)
        out["n_clusters"] = int(used.sum())
        inf = sum(r[0]/total*r[2] for r in valid)
        self._infer(out, used, inf, [(r[0]/total, r[4]) for r in valid])
        return out

    @staticmethod
    def _infer(out, used, inf, arrays):
        g = int(used.sum())
        delta = float(np.linalg.norm(inf)*np.sqrt(g/(g-1)))
        if delta < 1e-13:
            out["error"] = "degenerate_variance"
            return
        B = 2000
        rng = np.random.default_rng(20261212)
        sample = rng.integers(g, size=(B,g), dtype=np.int32)
        # The same draw of clusters is used for all contributing strata.
        weights = np.bincount((sample+np.arange(B, dtype=np.int32)[:,None]*g).ravel(),
                              minlength=B*g).reshape(B,g).astype(float)
        bd, mass = np.zeros(B), np.zeros(B)
        for w, counts in arrays:
            y,n,x,k = np.einsum("ij,kj->ki", weights, counts[:,used], optimize=False)
            ok = (n > 0) & (k > 0)
            bd[ok] += w*100*(y[ok]/n[ok] - x[ok]/k[ok])
            mass[ok] += w
        ok = mass > .5
        bd = bd[ok]/mass[ok]
        if len(bd) < B//2:
            out["error"] = "sparse_bootstrap"
            return
        boot = float(np.std(bd, ddof=1))
        se = max(delta, boot)
        d = out["diff_pp"]
        # Same two normal priors as the original film. Work on the log scale
        # for the positive-wave alternative to avoid division by tiny tails.
        out['bf01'] = {}
        for tau in (.50,1.00):
            z = d*tau/(se*np.hypot(se,tau))
            log_bf = np.log(np.hypot(se,tau)/se) - .5*z*z
            out['bf01'][f'tau_{tau:.2f}pp'] = dict(tau_pp=tau,
                bf01_two_sided=float(np.exp(log_bf)),
                bf01_positive_wave=float(np.exp(log_bf-np.log(2)-log_ndtr(z))))
        out.update(se_cluster_pp=delta, se_boot_pp=boot, se_used_pp=se,
                   p_two_sided=float(2*ndtr(-abs(d)/se)), valid_boot=int(ok.sum()),
                   ci95_pp=np.percentile(bd, [2.5,97.5]).tolist(),
                   ci90_pp=np.percentile(bd, [5,95]).tolist(),
                   tost_p={f"{margin:.2f}": float(ndtr((abs(d)-margin)/se))
                           for margin in (.15,.25,.5,1.,2.)})
