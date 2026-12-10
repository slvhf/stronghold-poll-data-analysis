"""Data, finite-state shop counterfactuals and inference shared by the audit scripts."""
from pathlib import Path
from itertools import combinations
import json, math, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy import stats, optimize, special
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_final"
SPEC = json.loads((ROOT / "v3_1_1_shop_spec.json").read_text("utf-8-sig"))
def split(x):
    return set(filter(None, str(x).split("|"))) if pd.notna(x) else set()
levels = np.arange(1,7)
copies = np.array(list(map(float,SPEC["pool_copies_multi"].values())))
itemcopies = np.array(list(map(float,SPEC["item_pool_copies_multi"].values())))
core = set(SPEC["ban_rules"]["drawableCoreBonds"])
addons = SPEC["ban_rules"]["drawableAddonBonds"]
always = set(SPEC["ban_rules"]["neverBannedAddonBonds"])
ops = pd.DataFrame(SPEC["chess_catalog"]).query("inNormalShopPool").reset_index(drop=True)
items = pd.DataFrame(SPEC["item_catalog"])
normal = items.query("inNormalShopPool").reset_index(drop=True)
oid = dict(zip(ops.chessId,ops.index))
tiers = ops.tier.to_numpy(int)
cc = [set(b)&core for b in ops.bonds]
bb = [set(b) for b in ops.bonds]
addon_masks = [set(s)|always for s in combinations(sorted(addons),6)]
addon_ok = np.array([[bool(b & a) for b in bb] for a in addon_masks])
r = pd.read_parquet(DATA/"rolls_raw_clean.parquet").sort_values(["video_id","t_sec","roll_idx"]).reset_index(drop=True)
r["v"],vids = pd.factorize(r.video_id,sort=True)
r["fold"] = r.groupby("v").cumcount()%2
r["g"] = 2*r.v+r.fold
r["key"] = r.g*6+r.shop_level-1
r["up"] = pd.factorize(r.uploader)[0]
r["rid"] = r.index
r["all"] = True
names = {"ZL":"is_zero_lingzhi_zero_mira_roll","ZM":"is_zero_mira_strict_roll","KB":"is_known_band_zero_mira_roll","CB":"is_clean_baseline_roll","CP":"is_complete_roll","ALL":"all"}
c = pd.read_parquet(DATA/"card_draws_clean.parquet").merge(r[["clean_roll_id","rid","v","up","g","key","inferred_active_core_bonds","all","fold"]],on="clean_roll_id",validate="many_to_one")
tr = pd.read_parquet(DATA/"all_transitions_clean.parquet")
summary = pd.read_csv(DATA/"matches_summary.csv")
ng = 2*len(vids)
nk = ng*6
rr = r.groupby("v").first().sort_index()
upg = np.repeat(rr.up.to_numpy(),2)
active = [split(x) for x in rr.inferred_active_core_bonds]
c["oi"] = c.op_id.map(oid).fillna(-1).astype(int)
c["canonical"] = c.op_id.str.match(r"^DIY:char_\d+_[a-z0-9]+$",na=False)
canon = c[c.canonical].groupby(["v","tier"]).op_id.unique().to_dict()
def diy_names(v,t):return canon.get((v,t),())
seen = np.array([[len(diy_names(v,t)) for t in levels] for v in range(len(vids))])
def diy_count(mode):
    if mode=="seen":return np.repeat(seen,2,axis=0)
    return np.tile([0,0,0,0,mode,mode],(ng,1))
evidence = c[(c.oi>=0)&(c.conf>=.90)&c.is_complete_roll&~c.is_special_refresh_suspected&~c.is_backup&~c.is_frozen]
hist = np.zeros((ng,len(ops)),int)
np.add.at(hist,(evidence.g,evidence.oi),1)
coreless = np.array([not bool(b) for b in cc])
eligible,group_idx,diagnostics,core_cross = [],[],[],[]
allcores = [set(x) for x in combinations(sorted(core),5)]
core_grid = np.array([[bool(b&s) for b in cc] for s in allcores])
for g in range(ng):
    v=g//2
    n=hist[g^1]
    penalty=(~addon_ok[:,coreless]).astype(int)@n[coreless]
    best=np.flatnonzero(penalty==penalty.min())
    ck=(core_grid|coreless).astype(int)@n
    support_core=[allcores[i] for i in np.flatnonzero(ck==ck.max())]
    core_cross.append(len(support_core)==1 and support_core[0]==active[v])
    cm=np.array([bool(b&active[v]) for b in cc])
    arr=cm|(addon_ok[best]&coreless)
    eligible.append(arr)
    group_idx.extend([g]*len(arr))
    diagnostics.append((len(best),int(penalty.min()),int(n[coreless].sum()),active[v] in support_core))
state=np.vstack(eligible)
sg=np.array(group_idx)
start=np.flatnonzero(np.r_[True,np.diff(sg)!=0])
sz=np.bincount(sg,minlength=ng)
ones=np.eye(6)[tiers-1]
counts=state.astype(float)@ones
def avg_state(x):
    return np.add.reduceat(x,start,axis=0)/sz.reshape((-1,)+(1,)*(x.ndim-1))
def calc_prob(mode,logw=None):
    mass=(counts+diy_count(mode)[sg])*copies
    if logw is not None:mass=mass*np.exp(logw)
    probs=np.zeros((ng,6,6))
    for l in levels:
        p=mass[:,:l]
        probs[:,l-1,:l]=avg_state(p/p.sum(axis=1,keepdims=True))
    return probs.reshape(nk,6)
cache={mode:calc_prob(mode) for mode in [0,2,6,"seen"]}
def stratum_card(g,t):
    h=eligible[g][:,tiers==t]
    return (h/h.sum(axis=1,keepdims=True)).mean(axis=0)
card_cond=np.zeros((ng,len(ops)))
for g in range(ng):
    for t in levels:card_cond[g,tiers==t]=stratum_card(g,t)
def tier_counts(df,col="tier"):
    valid=df[df[col].between(1,6)&df[col].le(df.shop_level)]
    y=np.zeros((nk,6))
    np.add.at(y,(valid.key.to_numpy(),valid[col].to_numpy(int)-1),1)
    return y
def prob_table(y):
    yl=y.reshape(ng,6,6).sum(axis=0)
    return yl/np.maximum(1,yl.sum(axis=1,keepdims=True))
def ll(y,p):
    ok=y>0
    if np.any(p[ok]<=0):return -np.inf
    return float(y[ok]@np.log(p[ok]))
def fit(y,mode="seen"):
    def fun(b):return -ll(y,calc_prob(mode,np.r_[0,b]))
    res=optimize.minimize(fun,np.zeros(5),method="L-BFGS-B",bounds=[(-5,5)]*5,options={"ftol":1e-12})
    if not res.success:raise RuntimeError(res.message)
    return np.r_[0,res.x],-res.fun
def pf(p):
    return "—" if not np.isfinite(p) else ("<1e-300" if p<1e-300 else f"{p:.3g}")
def vec(a,dec=1):return " / ".join(f"{v:.{dec}f}" for v in a)
def wilson(x,n):
    if not n:return np.nan,np.nan
    p=x/n
    z=stats.norm.ppf(.975)
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    w=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return max(0,mid-w),min(1,mid+w)
def prop(x,n):
    if n==0:return "—"
    lo,hi=wilson(x,n)
    return f"{100*x/n:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
def estimate(score,exposure,clusters,null=0):
    """Ratio with cluster-summed estimating equation, finite-cluster t reference."""
    a,b,h=map(np.asarray,(score,exposure,clusters))
    valid=np.isfinite(a)&np.isfinite(b)
    a,b,h=a[valid],b[valid],h[valid]
    if not len(h) or b.sum()<=0:return (np.nan,)*4
    val=a.sum()/b.sum()
    hi=pd.factorize(h)[0]
    u=np.bincount(hi,weights=a-b*val)
    k=len(u)
    if k<2:return val,np.nan,np.nan,np.nan
    se=np.sqrt(k/(k-1)*np.dot(u,u))/b.sum()
    w=stats.t.ppf(.975,k-1)*se
    p=2*stats.t.sf(abs(val-null)/se,k-1) if se>1e-14 else (1. if abs(val-null)<1e-12 else 0.)
    return val,val-w,val+w,p
def fmt(est,scale=1,dec=2):
    return "—" if not np.isfinite(est[0]) else (f"{est[0]*scale:.{dec}f} [{est[1]*scale:.{dec}f}, {est[2]*scale:.{dec}f}]" if np.isfinite(est[1]) else f"{est[0]*scale:.{dec}f} [unidentified]")
def resid_test(a,b,h):
    a,b=np.broadcast_arrays(a,b)
    return estimate(a-b,np.ones_like(a),h)
def slopes(y,ref,keep=None,cluster="up"):
    n=y.sum(1)
    k=np.arange(nk)
    lev=k%6+1
    cl=upg[k//6] if cluster=="up" else k//12
    out=[]
    for ls in [list(levels[1:])]+[[l] for l in levels[1:]]:
        sa=np.zeros(nk)
        sb=np.zeros(nk)
        mask=(n>0)&np.isin(lev,ls)
        if keep is not None:mask &= keep
        for l in ls:
            f=mask&(lev==l)
            if not f.any():continue
            x=ref[f,:l]
            dx=x-np.average(x,axis=0,weights=n[f])
            sa[f]=(dx*y[f,:l]).sum(1)
            sb[f]=n[f]*(dx*dx).sum(1)
        out.append((estimate(sa[mask],sb[mask],cl[mask]),estimate(sa[mask],sb[mask],cl[mask],1)[3],int(n[mask].sum()),len(set(k[mask]//12))))
    return out
def matrix_test(obs,expected):
    live=expected>1e-10
    imp=int(np.asarray(obs)[~live].sum())
    x=float((((np.asarray(obs)[live]-expected[live])**2)/expected[live]).sum())
    return x,max(0,int(live.sum())-1),imp
def cluster_wald(scores,clusters):
    a=np.asarray(scores,float)
    df=pd.DataFrame(a).groupby(np.asarray(clusters)).sum().to_numpy()
    k=len(df)
    if k<3:return np.nan
    cov=np.atleast_2d(np.cov(df,rowvar=False))*k
    rank=np.linalg.matrix_rank(cov)
    if not rank or k<=rank+1:return np.nan
    stat=df.sum(0)@np.linalg.pinv(cov)@df.sum(0)
    return stats.f.sf(stat*(k-rank)/(rank*(k-1)),rank,k-rank)
class Report:
    def __init__(self):self.lines=[]
    def add(self,s):self.lines.extend([s,""])
    def table(self,headers,rows):
        def line(row):return "| "+" | ".join(str(x).replace("|","/") for x in row)+" |"
        self.lines.extend([line(headers),line(["---"]*len(headers)),*(line(row) for row in rows),""])
