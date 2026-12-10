"""Rebuild the Markdown audit. Run python -B -X utf8 astra_analysis.py in scratch."""
from astra_shop_pool import *
from astra_shop_events import snapshots,pages,equipment
from collections import Counter
import hashlib
R=Report()
appendix=Report()

def cohort(name,df=c):return df[df[names[name]]]
def as_match(y,p):
    """Collapse the two prediction folds to one exposure-weighted x per video and level."""
    yy=y.reshape(-1,2,6,6)
    n=yy.sum(3,keepdims=True)
    pp=(p.reshape(-1,2,6,6)*n).sum(1)/np.maximum(1,n.sum(1))
    return np.repeat(yy.sum(1)[:,None,:,:]/2,2,axis=1).reshape(nk,6),np.repeat(pp[:,None,:,:],2,axis=1).reshape(nk,6)
def per_match_slopes(y,p,keep=None,cluster="up"):
    if keep is not None:y=y*np.asarray(keep)[:,None]
    yy,pp=as_match(y,p)
    return slopes(yy,pp,cluster=cluster)
def overview(badges,nlogs):
    R.add("# What the 4-player Abyss shops reveal")
    R.add("**Scope.** CN 2.8.01, act3autochess-v3_1_1. The unit called “match” below is one contributing video ID. A refresh, a chess draw, an equipment draw and an adjacent pair have different denominators. Sections 1–9 estimate those quantities. Section 10 gives the simulator decisions.")
    R.add("## Evidence and identification")
    diag=np.array(diagnostics)
    R.add(f"{len(summary)} accepted video IDs yielded {len(r):,} refreshes in {len(vids)} contributing IDs, {r.bvid.nunique()} BVIDs and {r.uploader.nunique()} contributing uploaders. {len(tr):,} transitions contain {int((tr.event_type=='buy_only').sum())} buy-only and {int((tr.event_type=='freeze_toggle').sum())} freeze-toggle rows. Existing snapshot records aligned by time and event in {nlogs} contributing videos supply the independent badge and purchase checks. Shop-level labels, leader identities, Miracle layers and active bonds remain video-derived.")
    R.table(["Cohort","Flag","Pages","Matches","Uploaders","Logged chess draws","Equipment IDs"],[[n,f,len(cohort(n,r)),cohort(n,r).v.nunique(),cohort(n,r).up.nunique(),len(cohort(n)),cohort(n,r).item_id.notna().sum()] for n,f in names.items()])
    R.add(f"Each video supplies five inferred active cores. Only {(rr.n_observed_core_bonds==5).sum()}/{len(vids)} contributing videos have exactly five observed core identities. For each alternating-page half we enumerate all 462 legal addon masks, retain those with the fewest contradictory high-confidence, complete, non-special coreless draws in the opposite half, and average predictions over ties. {sum(sz==1)}/{ng} halves have a unique minimizer, {sum(diag[:,1]==0)} have zero contradictory training observations, and {sum(core_cross)}/{ng} independently reproduce the supplied five cores as the unique best of 252 possibilities. These are exact fresh-pool calculations conditional on inferred states. Addon ties use equal weights, not estimated posterior odds. DIY sensitivity spans zero, two or six slots per high tier and the lower bound from canonical IDs actually seen. Core labels and seen DIY IDs still use the whole video.")
    R.add("Proportions with [95%] use pointwise Wilson intervals unless specified. Regression, contrast and score intervals aggregate residuals by uploader with a finite-cluster t reference. Repeated page and match dependence within an uploader is retained. Model LL/AIC/BIC are draw-level composite scores, G/χ² p-values are nominal, and sparse cells, shared videos and noisy labels limit their interpretation. Nominal tests across many cells are exploratory. A null-compatible interval does not establish equivalence.")
def tiers_section(badges):
    R.add("## 1. Chess tier odds and the ban experiment")
    R.add("The discriminator is draw-weighted regression of a match’s observed share on its surviving copy share, with a separate intercept for every level × tier. Fold predictions are averaged using held-out draw exposures before regression. The pooled slope uses only within-level, within-tier variation across matches. L1 has a single possible tier and no slope. p₀ and p₁ test slopes zero and one. Neither endpoint by itself identifies the mechanism when stock and ban measurement contain error.")
    modelrows=[];betarows=[];tables=[];cvrows=[];wrows=[]
    for n in names:
        q=cohort(n)
        y=tier_counts(q)
        p=cache["seen"]
        s=per_match_slopes(y,p)
        for label,z in zip(["L2–6",2,3,4,5,6],s):
            if n=="ZM" or label=="L2–6":
                e,p1,nd,nv=z;betarows.append([n,label,nd,nv,fmt(e),pf(e[3]),pf(p1)])
        if n=="ZM":
            for label,keep,ref,cl in [
                ("exactly 5 observed cores",np.repeat(rr.n_observed_core_bonds.to_numpy()==5,12),p,"up"),
                ("cross-confirmed cores",np.repeat(core_cross,6),p,"up"),
                ("unique addon mask",np.repeat(sz==1,6),p,"up"),
                ("no addon contradictions",np.repeat(np.array(diagnostics)[:,1]==0,6),p,"up"),
                ("match clusters",None,p,"v"),
                ("0 DIY",None,cache[0],"up"),("2+2 DIY",None,cache[2],"up"),("6+6 DIY",None,cache[6],"up")]:
                e,p1,nd,nv=per_match_slopes(y,ref,keep,cl)[0]
                betarows.append([n,label,nd,nv,fmt(e),pf(e[3]),pf(p1)])
            # Alternative ignores addon evidence and averages exactly over all 462 legal masks.
            prior=np.zeros((ng,6,6))
            for v in range(len(vids)):
                cm=np.array([bool(b&active[v]) for b in cc])
                m=((cm|(addon_ok&coreless)).astype(float)@ones+seen[v])*copies
                for l in levels:
                    shares=(m[:,:l]/m[:,:l].sum(1,keepdims=True)).mean(0)
                    prior[2*v:2*v+2,l-1,:l]=shares
            e,p1,nd,nv=per_match_slopes(y,prior.reshape(nk,6))[0]
            betarows.append([n,"all addon masks prior",nd,nv,fmt(e),pf(e[3]),pf(p1)])
        tab=prob_table(y)
        w,fitll=fit(y)
        models=[(f"M1 {m}",ll(y,cache[m]),0) for m in [0,2,6,"seen"]]+[("M2 seen",fitll,5),("M3 fixed",ll(y,np.tile(tab,(ng,1))),15)]
        for label,score,k in models:
            modelrows.append([n,label,int(y.sum()),f"{score:.1f}",f"{2*k-2*score:.1f}",f"{k*np.log(y.sum())-2*score:.1f}"])
        wrows.append([n,vec(np.exp(w),3),pf(stats.chi2.sf(2*(fitll-ll(y,p)),5))])
        pl=(y.sum(1)[:,None]*p).reshape(ng,6,6).sum(0)
        ctab=y.reshape(ng,6,6).sum(0)
        for l in levels:
            total=int(ctab[l-1].sum())
            cells=[prop(int(x),total) for x in ctab[l-1,:l]]
            row=[n,l,total," / ".join(cells),vec(pl[l-1,:l]*100/total)]
            if n=="ZM":tables.append(row)
            if n!="ZM":tier_append.append(row)
        if n=="ZM":
            # Uploader-held-out fivefold predictive scores with Jeffreys smoothing on the fitted table.
            held=np.repeat(upg,6)%5
            cv=np.zeros((nk,3))
            for f in range(5):
                train=y*(held!=f)[:,None]
                wt,_=fit(train)
                z=train.reshape(ng,6,6).sum(0)+np.tri(6)*.5
                tab2=z/z.sum(1,keepdims=True)
                for j,pr in enumerate([p,calc_prob("seen",wt),np.tile(tab2,(ng,1))]):
                    cv[held==f,j]=special.xlogy(y[held==f],np.maximum(pr[held==f],1e-300)).sum(1)
            for j,label in enumerate(["M1 seen","M2 seen","M3 fixed"]):
                ok=y.sum(1)>0
                e=estimate(cv[ok,j]-cv[ok,0],y[ok].sum(1),np.repeat(upg,6)[ok])
                cvrows.append([label,int(y.sum()),f"{cv[:,j].sum():.1f}",fmt(e,1,4),pf(e[3])])
            diff=estimate((cv[:,1]-cv[:,2])[ok],y[ok].sum(1),np.repeat(upg,6)[ok])
            cvrows.append(["M2 − M3",int(y.sum()),f"{cv[:,1].sum()-cv[:,2].sum():.1f}",fmt(diff,1,4),pf(diff[3])])
    R.table(["Cohort","Contrast","Draws","Videos","Slope [95%]","p₀","p₁"],betarows)
    R.table(["Cohort","L","In-support N","Observed tier % [95%] T1…L","M1 seen T1…L %"],tables)
    R.table(["Cohort","M2 relative copy multipliers (T1 = 1)","Nominal LR p vs M1 seen, 5 df"],wrows)
    R.table(["ZM uploader-held-out","Draws","Held-out log L / difference","Gain per draw [95%] vs M1 or named comparator","p"],cvrows)
    appendix.add("### Chess tier curves across the other cohorts")
    appendix.table(["Cohort","L","N","Observed tier % [95%]","M1 seen %"],tier_append)
    appendix.add("### Chess model comparison by cohort")
    appendix.table(["Cohort","Model","Draws","log L","AIC","BIC"],modelrows)
    R.add("M2 estimates relative effective weights. Absolute copy counts cancel out of the probabilities. M3 estimates all 15 free per-level probabilities. The appendix gives all scenario scores. Above-level cards are counted under special events and are outside all three ordinary models.")
    R.add("### Recognition and complete-page selection")
    joined=badges.merge(r[["rid","shop_level","is_complete_roll"]],on="rid")
    cv=[]
    for t in levels:
        a=c[c.tier==t]
        b=joined[joined.badge==t]
        cv.append([t,len(a),f"{a.conf.mean():.3f}",prop(a.op_id.isna().sum(),len(a)),prop((a.conf<.7).sum(),len(a)),prop(a.is_complete_roll.sum(),len(a)),len(b),prop((b.identified==0).sum(),len(b)),prop((b.tier==t).sum(),len(b))])
    R.table(["Tier","Logged tier N","Mean ID conf","Missing ID %","Conf <.70 %","On complete page %","Linked badge N","No exported ID % by badge","Export tier agrees %"],cv)
    R.add(f"Of {int(r.k_slots.sum()):,} physical chess slots, {len(c):,} have draw rows and {int(c.op_id.isna().sum()):,} of those lack an ID. The exported independent badge field is populated on {c.badge_tier.notna().sum()} draws. Snapshot badge comparisons use linked occupied slots with badge confidence ≥.90 and include exported missing tiers as disagreements. Same-page selection can distort T3 and high-cost shares.")
    rows=[]
    for l in [3,6]:
        for label,q in [("all emitted",c),("complete",cohort("CP")),("zero Mira",cohort("ZM"))]:
            a=q[(q.shop_level==l)&q.tier.notna()]
            rows.append([l,label,len(a),prop((a.tier==3).sum(),len(a)),f"{cache['seen'][a.key,2].mean()*100:.2f}"])
        a=joined[joined.shop_level==l];rows.append([l,"linked badge",len(a),prop((a.badge==3).sum(),len(a)),"—"])
    R.table(["L","T3 sensitivity","Draws","T3 % [95%]","M1 seen %"],rows)

def operators():
    R.add("## 2. Operator identity, backup and DIY")
    R.add("For every built-in draw of the observed tier, give equal mass to eligible IDs within that match and tier, averaging over tied addon states. This conditions away the tier curve. Aggregate observed and expected counts across matches. The parametric p-value simulates the actual stratum exposures under that null, including sparse operators (399 replications, add-one p). Unsupported IDs are counted as contradictions. Identity-class ratios have uploader-clustered intervals.")
    rng=np.random.default_rng(20261208)
    rows=[];cats=[];rrs=[]
    classes={"PRESET":ops.chessType.eq("PRESET").to_numpy(),"NORMAL":ops.chessType.eq("NORMAL").to_numpy(),"one core":np.array([len(b)==1 for b in cc]),"multiple cores":np.array([len(b)>1 for b in cc]),"coreless":coreless,"星极":ops.name.eq("星极").to_numpy()}
    for name in list(names)[:-1]:
        q=cohort(name)
        q=q[(q.oi>=0)&q.tier.le(q.shop_level)]
        global_stat=0;pooled_mc=np.zeros(399)
        for (l,t),a in q.groupby(["shop_level","tier"]):
            ii=np.where(tiers==t)[0]
            exp=np.zeros(len(ii)); sim=np.zeros((399,len(ii)))
            for g,n in a.g.value_counts().items():
                pr=card_cond[g,ii]
                exp+=n*pr
                sim+=rng.multinomial(n,pr,size=len(sim))
            obs=np.bincount(a.oi,minlength=len(ops))[ii]
            live=exp>0
            stat,df,imp=matrix_test(obs,exp)
            mstat=((sim[:,live]-exp[live])**2/exp[live]).sum(1)
            pv=(1+(mstat>=stat-1e-10).sum())/400 if not imp else 0
            global_stat+=stat;pooled_mc+=mstat
            if name=="ZM":rows.append([l,int(t),len(a),f"{stat:.1f}",df,imp,pf(pv) if not imp else "zero support"])
        for label,mask in classes.items():
            obs=mask[q.oi.to_numpy()].astype(int)
            pp=np.array([(card_cond[g,mask&(tiers==t)]).sum() for g,t in zip(q.g,q.tier)])
            e=estimate(obs,pp,q.up,1)
            if name=="ZM" or label in ("multiple cores","星极"):cats.append([name,label,len(q),int(obs.sum()),f"{pp.sum():.1f}",fmt(e),pf(e[3])])
        unsupported=int((card_cond[q.g,q.oi]==0).sum())
        rrs.append([name,len(q),unsupported,f"{global_stat:.1f}",pf((1+(pooled_mc>=global_stat).sum())/400)])
    R.table(["ZM level","Tier","N","Pearson χ²","Reference df","Pooled zero-support hits","MC p"],rows)
    R.table(["Cohort","Built-in N","Draws forbidden in their own stratum","Σχ²","MC p for pooled identity residual"],rrs)
    R.table(["Cohort","Class","Draws","Observed","Expected","O/E [95%]","p vs 1"],cats)
    hidden={x["chessId"]:x["name"] for x in SPEC["chess_catalog"] if x["isHidden"]}
    R.add("Hidden IDs in all identified rows. "+", ".join(f"{n} {sum(c.op_id==i)}" for i,n in hidden.items())+f". Backup-labelled rows total {int(c.is_backup.sum())}, including {int((c.is_backup&(c.oi>=0)).sum())} with a visible built-in ID and {int((c.is_backup&(c.oi<0)).sum())} unresolved. The same resolved IDs enter the within-tier test. 星极’s merge requirement is tested through its individual O/E.")
    diy=c[c.is_diy]
    raw=diy.groupby(["v","tier"]).op_id.nunique().unstack(fill_value=0).reindex(range(len(vids)),fill_value=0)
    R.table(["Tier","Raw DIY draws","Canonical draws","Videos with any raw","Raw counts per video (number of IDs → videos)","Canonical counts per video","Max canonical"],[[t,int((diy.tier==t).sum()),int((c.canonical&(c.tier==t)).sum()),int((raw[t]>0).sum()),str(dict(sorted(Counter(raw[t]).items()))),str(dict(sorted(Counter(map(int,seen[:,t-1])).items()))),int(max(seen[:,t-1]))] for t in [5,6]])
    out=[]
    for name in names:
        q=cohort(name)
        for t in [5,6]:
            a=q[(q.tier==t)&(q.shop_level>=t)&(q.canonical|(q.oi>=0))].copy()
            num=seen[a.v,t-1]
            built=(~a.canonical).astype(int).to_numpy()
            bper=np.array([np.mean(1/(counts[start[g]:start[g]+sz[g],t-1])) for g in a.g])
            # Per-card comparison in videos with at least one identified DIY of this tier.
            use=num>0
            if not use.any():continue
            e=estimate(a.canonical.to_numpy()[use]/num[use],(built*bper)[use],a.up.to_numpy()[use],1)
            out.append([name,t,int(use.sum()),int(a.canonical[use].sum()),len(set(a.v[use])),fmt(e),pf(e[3])])
    R.table(["Cohort","Tier","Identifiable tier draws in DIY-seen videos","DIY","Videos","Per seen DIY / per eligible built-in [95%]","p"],out)
    R.add("Canonical IDs match DIY:char_<number>_<name>. Free-text IDs include equipment names, and a canonical ID can carry different decoded tiers. Unseen selections inflate the per-seen-ID rate. Neither a private pool nor a limit shared across seats is identifiable without the four loadouts. A literal zero-DIY runtime cannot generate a verified custom operator.")

def affinity():
    R.add("## 5. Active core bonds and leader affinity")
    R.add("Restrict to identified built-ins, known top-bar state and inferred unbanned core candidates. For each draw create one opportunity for each of the match’s five unbanned factions. A multi-core card can hit more than one. Subtract the expected faction share conditional on tier and match. The activation coefficient compares on/off top-bar observations within the very same video × faction × level × tier. Only switching strata identify it. The leader contrast compares its faction with other unbanned factions within each draw, subtracting their respective expected shares.")
    bonds=sorted(core)
    memb=np.array([[b in cs for b in bonds] for cs in cc])
    pmat=card_cond[:,:,None]*memb[None,:,:]
    ref=np.stack([pmat[:,tiers==t].sum(axis=1) for t in levels],axis=1)
    path=Path(r"data/game_spec\act3autochess-v3_1_1\bands.json")
    banddata=json.loads(path.read_text("utf-8-sig"))
    rows=[]
    for name in list(names)[:-1]:
        q=cohort(name)
        q=q[(q.oi>=0)&q.tier.le(q.shop_level)].copy()
        q=q.merge(r[["rid","active_bonds","has_active_bonds_info"]],on="rid")
        q=q[q.has_active_bonds_info]
        parts=[]
        lead=[]
        for bidx,bond in enumerate(bonds):
            mask=np.array([bond in active[v] for v in q.v])
            a=q[mask]
            vals=memb[a.oi,bidx].astype(float)-ref[a.g,a.tier.astype(int)-1,bidx]
            parts.append(pd.DataFrame(dict(v=a.v,up=a.up,l=a.shop_level,t=a.tier,b=bidx,x=[int(bond in split(s)) for s in a.active_bonds],y=vals)))
        long=pd.concat(parts)
        group=long.groupby(["v","b","l","t"])
        x=long.x-group.x.transform("mean")
        y=long.y-group.y.transform("mean")
        live=x.abs()>1e-10
        e=estimate((x*y)[live],(x*x)[live],long.up[live])
        rows.append([name,"activation",len(q),int(live.sum()),long.v[live].nunique(),fmt(e,100),pf(e[3])])
        for a in q.itertuples():
            bs=set(banddata.get(a.band_hint_id,{}).get("bondIds",[]))&active[a.v]
            if not bs:continue
            ix=[bonds.index(b) for b in bs]
            ix2=[bonds.index(b) for b in active[a.v]-bs]
            res=memb[a.oi].astype(float)-ref[a.g,int(a.tier)-1]
            lead.append((res[ix].mean()-res[ix2].mean(),a.up,a.v))
        if lead:
            y,h,v=zip(*lead)
            e=resid_test(y,0,h)
            rows.append([name,"leader faction",len(y),len(y),len(set(v)),fmt(e,100),pf(e[3])])
    R.table(["Cohort","Contrast","Draws","Identifying opportunities","Videos","Adjusted difference pp [95%]","p"],rows)
    R.add("Leader mapping uses official bands.json bondIds. General leaders with no faction field supply no leader contrast. Deployment membership itself is unavailable. The top-bar estimate concerns active core factions and does not identify a causal effect of every deployed unit or addon.")

def trend(a,values,xvar="round"):
    q=a.reset_index(drop=True)
    x=q[xvar]-q.groupby("v")[xvar].transform("mean")
    y=np.array(values,dtype=float)
    if y.ndim==1:y=y[:,None]
    live=x.abs().to_numpy()>1e-10
    if not live.any():return [(np.nan,)*4 for _ in y.T],np.nan,0
    # Residualize outcomes too for cluster scores under H0.
    y-=pd.DataFrame(y).groupby(q.v.to_numpy()).transform("mean").to_numpy()
    dx=x.to_numpy()[live];u=q.up.to_numpy()[live];y=y[live]
    est=[estimate(dx*col,dx**2,u) for col in y.T]
    return est,cluster_wald(dx[:,None]*y,u),int(live.sum())

def drift(pair_info):
    R.add("## 7. Round drift at fixed shop level")
    R.add("Linear trends use within-video differences in round at fixed shop level. Slopes are percentage points per round with uploader-clustered intervals. The joint test uses all estimable tier contrasts. Popularity is a leave-one-uploader-out proxy, ranked within tier by linked buys per offered slot with a smoothed rate (buys+1)/(offers+10), top quartile. Only operators with at least five external offers enter the ranking. Observed tiers and inferred bans are held fixed for the popularity residual.")
    exposure=np.zeros((r.up.nunique(),len(ops)));buys=exposure.copy()
    for i,pairs in pair_info.items():
        up=r.at[i,"up"]
        for ident,b in pairs:
            exposure[up,oid[ident]]+=1;buys[up,oid[ident]]+=int(b)
    pop=np.zeros_like(exposure,bool)
    for up in range(len(pop)):
        n=exposure.sum(0)-exposure[up];x=buys.sum(0)-buys[up]
        for t in levels:
            pos=np.flatnonzero((tiers==t)&(n>=5))
            if len(pos):
                order=np.lexsort((pos,-((x[pos]+1)/(n[pos]+10))))
                pop[up,pos[order[:math.ceil(len(pos)/4)]]]=True
    rows=[];pops=[];early=[];trend_rows=[]
    for name in names:
        q=cohort(name)
        q=q[q.tier.le(q.shop_level)]
        for l,a in q.groupby("shop_level"):
            if l<2:continue
            est,p,n=trend(a,np.eye(l)[a.tier.to_numpy(int)-1])
            if name=="ZM":
                trend_rows.append([l,len(a),n,f"{int(a['round'].min())}–{int(a['round'].max())}"," / ".join(fmt(x,100) for x in est),pf(p)])
            if l>=3:
                rows.append([name,l,len(a),n,fmt(est[2],100),pf(est[2][3]),pf(p)])
                if name=="ZM":
                    mid=int(a["round"].median())
                    for label,b in [("≤"+str(mid),a[a["round"]<=mid]),(">"+str(mid),a[a["round"]>mid])]:
                        if len(b):early.append([l,label,len(b),prop((b.tier==3).sum(),len(b)),f"{100*cache['seen'][b.key,2].mean():.1f}"])
            if l>=4:
                a=a[a.oi>=0]
                z=pop[a.up,a.oi].astype(float)
                ev=np.array([card_cond[g,pop[up]&(tiers==t)].sum() for g,up,t in zip(a.g,a.up,a.tier)])
                ep,_,n=trend(a,z-ev)
                pops.append([name,l,len(a),n,prop(z.sum(),len(a)),fmt(ep[0],100),pf(ep[0][3])])
    R.table(["ZM L","Draws","Within-match varying N","Rounds","T1…L slopes pp/round [95%]","Joint p"],trend_rows)
    R.table(["ZM L","Round group","Draws","T3 % [95%]","M1 %"],early)
    R.table(["Cohort","L","Draws","Varying N","Popular % [95%]","Adjusted pp/round [95%]","p"],pops)
    appendix.add("### T3 round trends across the quality filters")
    appendix.table(["Cohort","L","Draws","Varying N","T3 pp/round [95%]","p","Joint p"],rows)
    R.add("Video rounds range from 1 through 16. The hidden-round label is retained as encoded by the cleaner. Purchase timing, stock held by three teammates, survivorship and promotion timing are unobserved jointly. These trends cannot uniquely quantify shared-stock depletion.")

def specials():
    R.add("## 8–9. Slot symmetry and special refreshes")
    R.add("Tests condition on each page’s composition: center one-hot tier or bond membership across positions before accumulating uploader scores. The omnibus slot tests combine level-specific χ²-style score tests with Bonferroni across the tested coordinates (all position pairs and tier or bond categories within each level). The p-values below use the minimum two-sided clustered marginal p times the number of estimable coordinates, so dependence between overlapping bond labels is allowed. Slot percentages are on complete pages, with L1 omitted for the exact-tier position diagnostic.")
    # Use vector arrays aligned to complete pages.
    chosen=r[r.is_complete_roll].copy()
    t=chosen[[f"slot{i}_tier" for i in range(5)]].to_numpy(float)
    idarr=chosen[[f"slot{i}_op_id" for i in range(5)]].to_numpy()
    fmap={name:i for i,name in enumerate(sorted({b for bonds in bb for b in bonds}))}
    bank=np.zeros((len(ops)+1,len(fmap)))
    for i,b in enumerate(bb):
        for x in b:bank[i,fmap[x]]=1
    opi=np.array([[oid.get(x,len(ops)) for x in row] for row in idarr])
    membership=bank[opi]
    filt={**{n:chosen[f].to_numpy() for n,f in list(names.items())[:-1]},
          "Mira≥100 (manual)":(chosen.mira_ge100_latched&chosen.event_type.eq("manual_refresh")).to_numpy(),
          "after 灵知":chosen.after_buy_lingzhi.to_numpy(),"over-level":chosen.has_over_level_card.to_numpy()}
    rows=[];more=[]
    for name,mask in filt.items():
        tests=[[],[]];h=chosen.up.to_numpy()
        for l in levels:
            wh=mask&(chosen.shop_level.to_numpy()==l)
            if not wh.any():continue
            k=int(chosen.k_slots[wh].iloc[0]);u=h[wh]
            for mode,array in enumerate([np.eye(7)[t[wh,:k].astype(int)],membership[wh,:k]]):
                for i,j in combinations(range(k),2):
                    diff=array[:,i,:]-array[:,j,:]
                    for col in diff.T:
                        if (col!=0).any():
                            _,_,_,p=estimate(col,np.ones(len(col)),u)
                            if np.isfinite(p):tests[mode].append(p)
        pp=[min(1,min(x)*len(x)) if x else np.nan for x in tests]
        mask=mask&(chosen.shop_level.to_numpy()>=2)
        if not mask.any():continue
        vals=t[mask];lv=chosen.shop_level.to_numpy()[mask,None]
        fracs=[prop(((vals[:,i]==lv[:,0])&np.isfinite(vals[:,i])).sum(),np.isfinite(vals[:,i]).sum()) for i in range(5)]
        rows.append([name,mask.sum()," / ".join(fracs),pf(pp[0]),pf(pp[1])])
        if name in ("over-level","after 灵知","Mira≥100 (manual)"):
            if name=="over-level":target=vals>lv
            elif name=="after 灵知":target=membership[mask,:,fmap["kjeragShip"]]>0
            else:target=vals==lv
            more.append([name,int(mask.sum())," / ".join(prop(int(target[:,i].sum()),int(np.isfinite(vals[:,i]).sum())) for i in range(5))])
    R.table(["Complete-page group","Pages L≥2","% tier=L by chess position 0…4 [95%]","Tier symmetry adjusted p","Bond symmetry adjusted p"],rows)
    R.table(["Target (over-tier / Kjerag / exact-tier)","Pages L≥2","Target % by chess position 0…4 [95%]"],more)
    R.add("For the contrast table, expected counts come from ZM pages of the same shop level. The standardization includes each group’s actual level mix. Both endpoints are observed, including pages with above-level cards. Cluster uncertainty for differences includes the estimated reference probabilities.")
    lv=chosen.shop_level.to_numpy(); k=chosen.k_slots.to_numpy()
    exact=np.nansum(t==lv[:,None],axis=1)
    mx=(np.nanmax(t,axis=1)==lv).astype(int)
    masks={**{n:chosen[f].to_numpy() for n,f in list(names.items())[:-1]},
           "Mira≥100 paid manual":(chosen.mira_ge100_latched&chosen.event_type.eq("manual_refresh")&~chosen.is_free_refresh).to_numpy(),
           "Mira≥100 round start":(chosen.mira_ge100_latched&chosen.event_type.eq("round_start")).to_numpy(),
           "free flag":chosen.is_free_refresh.to_numpy(),"paid manual":(chosen.event_type.eq("manual_refresh")&~chosen.is_free_refresh).to_numpy(),
           "round start":chosen.event_type.eq("round_start").to_numpy(),"Kjerag available":chosen.kjerag_active_in_match.to_numpy(),
           "Kjerag banned":(~chosen.kjerag_active_in_match).to_numpy(),"铃兰 leader":chosen.band_hint_id.eq("band_gain").to_numpy(),
           "shop-mod band":chosen.band_modifies_shop.to_numpy(),"known non-mod":(chosen.band_known&~chosen.band_modifies_shop).to_numpy(),
           "unknown band":(~chosen.band_known).to_numpy(),"after 灵知":chosen.after_buy_lingzhi.to_numpy(),
           "after HR record":chosen.after_buy_hr_record.to_numpy(),"after dice":chosen.after_buy_spec_dice.to_numpy()}
    out=[];per=[];ref=chosen.is_zero_mira_strict_roll.to_numpy()
    for name,m in masks.items():
        if not m.any():continue
        rec=[name,int(m.sum()),int(k[m].sum())]
        for y,w in [(exact,k),(mx,np.ones(len(mx)))]:
            total=0.;adj=np.zeros(len(chosen))
            for l in levels:
                a=m&(lv==l);b=ref&(lv==l)
                base=y[b].sum()/w[b].sum()
                total+=w[a].sum()*base
                adj[b]-=w[a].sum()/w[b].sum()*(y[b]-base*w[b])
                adj[a]+=y[a]-base*w[a]
            ix=m|ref
            e=estimate(adj[ix],(m*w)[ix],chosen.up.to_numpy()[ix])
            rec.extend([prop(y[m].sum(),w[m].sum()),f"{total/w[m].sum()*100:.1f}",fmt(e,100),pf(e[3])])
        out.append(rec)
        if name in ("ZM","Mira≥100 paid manual"):
            for l in levels:
                sub=m&(lv==l)
                if sub.any():per.append([name,l,int(sub.sum()),prop(exact[sub].sum(),k[sub].sum()),prop(mx[sub].sum(),sub.sum()),prop((t[sub,0]==l).sum(),sub.sum())])
    R.table(["Group","Pages","Slots","Tier=L %","Expected %","Δ pp [95%]","p","Max=L %","Expected %","Δ pp [95%]","p"],out)
    R.table(["Group","L","Pages","Exact tier slot % [95%]","Max=L % [95%]","Slot 0 exact % [95%]"],per)
    R.add("Flags overlap. The free flag can apply at round start or to an event tagged manual. A latched threshold does not timestamp a fresh activation. The observed positions cannot locate an override on a particular draw if an ordinary card in that position already meets the requirement. The clean filters use observed outcomes (including over-level and all-same-core pages), which can select on the endpoints.")

def run():
    pair_info,purchases,badges,nlogs=snapshots()
    overview(badges,nlogs)
    tiers_section(badges)
    operators()
    pairdata=pages(R,pair_info)
    affinity()
    equipment(R,pairdata)
    drift(pair_info)
    specials()
    verdict(R)
    R.add("## Reproduction")
    R.add("Run `python -B -X utf8 astra_analysis.py` from this directory. astra_shop_pool.py defines the finite-state model and astra_shop_events.py links snapshots and evaluates repeat and item outcomes. Inputs include the three Parquet tables, matches_summary.csv, the supplied spec, existing pipeline_run/extracted snapshots and the repository’s read-only official band affiliation map. No captures, simulator executions or training data were produced. The supplied theoretical_baseline.py defines the single-state comparison; this implementation batches its fresh-pool and finite-copy formulas over matched ban configurations.")
    R.add("### Input SHA-256")
    inputs=list(sorted(DATA.glob("*.parquet")))+[DATA/"matches_summary.csv",ROOT/"v3_1_1_shop_spec.json",ROOT/"theoretical_baseline.py"]
    R.table(["Input","SHA-256"],[(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs])
    R.add("## Detailed sensitivity tables")
    R.lines.extend(appendix.lines)
    (ROOT/"astra_shop_law_report.md").write_text("\n".join(R.lines)+"\n",encoding="utf-8")
def decisive_checks(R):
    R.add("### Directly observed Miracle layers and chess-slot order")
    q=r[r.is_complete_roll&r.event_type.eq("manual_refresh")&~r.is_free_refresh&~r.frozen_carryover&r.mira_ge100_latched]
    rows=[]
    for tag,a in [("latched",q),("visible ≥100",q[q.mira_layers_obs>=100]),("latched, unreadable now",q[q.mira_layers_obs.isna()]),("visible ≥100, L6",q[(q.mira_layers_obs>=100)&(q.shop_level==6)]),("visible ≥100, L6, other flagged effects removed",q[(q.mira_layers_obs>=100)&(q.shop_level==6)&~q.band_modifies_shop&~q.is_special_refresh_suspected])]:
        t=a[[f"slot{i}_tier" for i in range(5)]].to_numpy()
        l=a.shop_level.to_numpy()
        first=t[:,0]==l
        last=t[np.arange(len(a)),a.k_slots.to_numpy()-1]==l
        delta=last.astype(int)-first.astype(int)
        by=pd.Series(delta).groupby(a.up.to_numpy()).sum()
        nz=by[by!=0]
        p=stats.binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else np.nan
        rows.append([tag,len(a),a.v.nunique(),a.up.nunique(),f"{first.sum()} ({prop(first.sum(),len(a))})",f"{last.sum()} ({prop(last.sum(),len(a))})",int((t==l[:,None]).any(axis=1).sum()),pf(p)])
    R.table(["Paid, complete, unfrozen","Pages","Videos","Uploaders","First exact N (% [95%])","Last exact N (% [95%])","Any exact N","Uploader sign p, last vs first"],rows)
    R.add("The last position is k−1 among chess slots, after the dedicated item slot in screen order. On directly readable threshold pages it contains the guarantee at every observed level represented. A stale latch mixes in pages without this signature. The screen observation settles visible placement. If an engine sorts or reverses offers during projection, apply the correction at that mapping.")
    R.add("### Uncertainty in the chess multipliers and ban signal")
    y=tier_counts(cohort("ZM"));w,_=fit(y);pr=cache["seen"]
    def rowll(b):
        return special.xlogy(y,np.maximum(calc_prob("seen",np.r_[0,b]),1e-300)).sum(1)
    def score(b):
        return np.column_stack([(rowll(b+e)-rowll(b-e))/.0002 for e in np.eye(5)*.0001])
    b=w[1:]
    g=score(b)
    H=-np.column_stack([(score(b+e).sum(0)-score(b-e).sum(0))/.002 for e in np.eye(5)*.001])
    ok=y.sum(1)>0
    mat=pd.DataFrame(g[ok]).groupby(np.repeat(upg,6)[ok]).sum().to_numpy()
    M=len(mat);inv=np.linalg.pinv((H+H.T)/2)
    cov=inv@(mat.T@mat)*M/(M-1)@inv.T
    se=np.sqrt(np.maximum(np.diag(cov),0))
    width=stats.t.ppf(.975,M-1)*se
    R.table(["Tier","M2 multiplier, uploader-robust 95%","p vs 1"],[[j+2,f"{np.exp(b[j]):.3f} [{np.exp(b[j]-width[j]):.3f}, {np.exp(b[j]+width[j]):.3f}]",pf(2*stats.t.sf(abs(b[j])/se[j],M-1))] for j in range(5)])
    yy,px=as_match(y,pr);ranges=[]
    for l in levels[1:]:
        ok=(np.arange(nk)%6==l-1)&(yy.sum(1)>0)
        a=px[ok,:l]*100
        ranges.append([l," / ".join(f"{lo:.1f}–{hi:.1f}" for lo,hi in zip(a.min(0),a.max(0)))])
    R.table(["L","Match-level predicted range, percentage points T1…L"],ranges)
    R.add("### Equipment predictive gain and eligibility")
    it=normal.groupby("tier").size().reindex(levels).to_numpy()
    rows=[]
    for n in names:
        q=cohort(n,r);q=q[q.item_id.notna()&q.item_tier.le(q.shop_level)]
        j=q.item_tier.to_numpy(int)-1
        p=(it*itemcopies)[j]/np.cumsum(it*itemcopies)[q.shop_level.to_numpy()-1]
        s=np.log(p/cache[0][q.key,j])
        e=estimate(s,np.ones(len(s)),q.up)
        rows.append([n,len(s),fmt(e,1,4),pf(e[3])])
    R.table(["Cohort","Eligible IDs","Item-copy minus chess log score/draw [95%]","p"],rows)
    R.add("Two normal-catalogue hammer variants have zero observations even when their faction is active. The extractor loads non-golden item names directly from the item catalogue. Gift-only acquisition, eligibility and confusion among visually similar variants remain alternatives. At T5 the full sample has 0/1,763 电流维式重锤 despite roughly 147 expected if all 12 items were equally eligible. At T6 there are 0/157 终极维式重锤 against roughly 26 expected. Audit the candidate set before interpreting fine differences among tier models.")
    R.add("### Active addon and core bonds considered together")
    rows=[]
    for n in ["ZL","ZM","KB","CB","CP"]:
        a=cohort(n);a=a[(a.oi>=0)&a.tier.le(a.shop_level)].merge(r[["rid","active_bonds","has_active_bonds_info"]],on="rid")
        a=a[a.has_active_bonds_info]
        # Match × bond × level × tier FE. Include only factions with positive model support.
        num=[];den=[];h=[];nobs=0
        for bond in sorted(set.union(*bb)):
            m=np.array([bond in z for z in bb])
            pr=np.stack([card_cond[:,m&(tiers==t)].sum(1) for t in levels],axis=1)
            p=pr[a.g,a.tier.to_numpy(int)-1]
            use=p>0
            z=a[use].copy()
            z["x"]=[int(bond in split(s)) for s in z.active_bonds]
            z["y"]=m[z.oi].astype(float)-p[use]
            gb=z.groupby(["v","shop_level","tier"])
            x=z.x-gb.x.transform("mean");y=z.y-gb.y.transform("mean")
            ok=x.abs()>1e-10
            num.extend((x*y)[ok]);den.extend((x*x)[ok]);h.extend(z.up[ok])
            nobs+=ok.sum()
        e=estimate(num,den,h)
        rows.append([n,len(a),int(nobs),fmt(e,100),pf(e[3])])
    R.table(["Cohort","Built-in draws","Switching bond opportunities","Within-stratum activation Δ pp [95%]","p"],rows)
    R.add("### Direct contrasts between refresh and leader groups")
    rows=[]
    a=r[r.is_complete_roll].copy()
    tiers_a=a[[f"slot{i}_tier" for i in range(5)]].to_numpy()
    lv=a.shop_level.to_numpy()
    comparisons=[("free flag vs paid manual",a.is_free_refresh,(~a.is_free_refresh)&a.event_type.eq("manual_refresh")),("paid manual vs nonfree round start",(~a.is_free_refresh)&a.event_type.eq("manual_refresh"),(~a.is_free_refresh)&a.event_type.eq("round_start")),("Kjerag active vs banned",a.kjerag_active_in_match,~a.kjerag_active_in_match),("铃兰 vs Kjerag banned",a.band_hint_id.eq("band_gain")&a.kjerag_active_in_match,~a.kjerag_active_in_match),("known shop-mod vs known non-mod",a.band_known&a.band_modifies_shop,a.band_known&~a.band_modifies_shop)]
    for name,left,right in comparisons:
        left=np.asarray(left);right=np.asarray(right)
        row=[name,int(left.sum()),int(right.sum())]
        for obs,weight in [((tiers_a==lv[:,None]).sum(1),a.k_slots.to_numpy()),(np.nanmax(tiers_a,axis=1)==lv,np.ones(len(a)))]:
            score=np.zeros(len(a));den=np.zeros(len(a));used=np.zeros(len(a),bool)
            for l in levels:
                f=(lv==l)&left;g=(lv==l)&right
                if not f.any() or not g.any():continue
                used|=f|g
                ref=obs[g].sum()/weight[g].sum()
                score[f]+=obs[f]-ref*weight[f]
                score[g]-=weight[f].sum()/weight[g].sum()*(obs[g]-ref*weight[g])
                den[f]=weight[f]
            e=estimate(score[used],den[used],a.up.to_numpy()[used])
            row.extend([fmt(e,100),pf(e[3])])
        rows.append(row)
    R.table(["Contrast, weighted to first group’s level mix","First pages","Second pages","Exact-tier Δ pp [95%]","p","Max-tier Δ pp [95%]","p"],rows)

def verdict(R):
    R.add("## 10. Simulator verdict")
    R.add("### High-confidence divergences")
    R.add("**Equipment tier generation.** Replace the borrowed chess tier shares in the JS oracle and C++ production item roll. A fresh-pool baseline consistent with all three strict samples is P(item tier=t | L) = nₜ cₜ / Σⱼ≤ᴸ nⱼ cⱼ, with c = (4, 6, 7, 8, 7, 3) and n = normal item counts. On 3,118 in-support ZM items, item copies gain 151.2 log-likelihood units over chess shares. The nominal lack-of-fit p is .157 for item copies and 5.33×10⁻⁶⁰ for chess. Use item eligibility and stock from GameData. Compare weighting individual remaining copies against weighting eligible IDs by their caps during subsequent validation. Initial-stock odds cannot distinguish them. The unrestricted sample rejects an exact all-61-item fresh-stock curve (p=.0073). This supports changing the source of the tier weights while leaving the precise depletion rule open.")
    R.add("**Miracle offer position.** For the directly visible ≥100-layer, paid, unfrozen manual refresh, target the final visible chess slot (k−1) for the exact-tier override. Across 15 videos, all 131 pages placed an exact-level card there and 18 did so in the first position. At L6 the split is 55/55 versus 0/55. This diverges from the supplied first-unsold-slot baseline. Verify the UI-to-engine slot mapping in both implementations; use the same data-driven layer condition. Placement under freezing, and whether a departed bond retains the override, remain separate questions.")
    R.add("**Scope gap.** Canonical custom operators occur in the live pool (178 T5 and 11 T6 labels). The zero-DIY production configuration cannot represent these pages. Track the discrepancy under the existing deferred DIY scope. The evidence does not establish shared DIY stock, the configured selections in each seat or a six-slot private pool.")
    R.add("### Confirmed matches and compatible approximations")
    R.add("**Chess odds respond to pool composition.** The strict slope is 0.98 [0.46, 1.50] across 137 videos. The fitted fixed table loses 32.6 held-out log-likelihood units against current copy weights, p=.00762. Retain stock-sensitive chess odds. The strict T3 deficits at L3 and L6 survive conditioning on the inferred bans. In held-out uploaders the fitted multipliers gain only 0.0004 nats per draw over M1 [−0.0006, 0.0013]. Selection, recognition and actual holdings prevent assignment to new official copy counts.")
    R.add("**Affiliated equipment survives core bans.** Ten core-granting item IDs appeared with the corresponding core inferred banned. This includes 53 banned-side observations with exactly five observed cores and item confidence ≥.90. Keep giveBondId separate from shop eligibility. The two unobserved Victoria hammer variants cannot inform a faction-ban comparison.")
    R.add("**Duplicate identities are legal.** ZM has 17.9% duplicate pages versus 16.5% independent and 16.0% copy-without-replacement. ZL has 18.5% versus 17.9% independent (p=.471). Retain duplicate allowance; an exact fresh-pool independent process has measurable residuals. On 1,523 strict adjacent refreshes, multiset overlap is 0.404 versus 0.385, p=.162. The bought-versus-unsold paired excess was 2.96 pp [−1.57, 7.48]. These data give no basis for adding anti-repeat or a purchase-triggered draw bonus.")
    R.add("### Open questions and limits on a patch")
    R.add("The global within-tier operator-uniformity null fails in each cohort, but multi-core operators have O/E 0.99 [0.91, 1.07] and 星极 0.89 [0.73, 1.04] in ZM. Item IDs also have residual nonuniformity and modest excess repeats. Cross-fitted ban contradictions, recognition and teammate holdings make item- or operator-specific weights premature. The two hidden operators and all four excluded items have zero decoded occurrences. No deterministic hidden-card rule can be learned solely from zero counts.")
    R.add("The ZL active-core estimate is −0.48 pp [−2.11, 1.15], with no detectable leader affinity. Ordinary tier/position symmetry is compatible with ZM (adjusted p=.245). There are only 11 complete after-灵知 pages. T3 slopes at L4–L6 span zero. T5 increases at L5, and the popular-card trend varies by level. None identifies the purchases of the other seats. Keep depletion, special-command routing and small passive biases distinct from the confirmed equipment and Miracle changes.")
    decisive_checks(R)
if __name__=="__main__":
    tier_append=[]
    run()
