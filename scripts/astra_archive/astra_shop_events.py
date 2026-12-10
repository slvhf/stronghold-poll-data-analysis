"""Page dependence, snapshot purchases, equipment and special refreshes."""
from astra_shop_pool import *
from collections import Counter
from functools import lru_cache
from scipy.stats import binom
from bisect import bisect_left

def snapshots():
    """Link only existing snapshots to the same selected refresh. No frame extraction."""
    purchases, pair_info, badges = [],{},[]
    matched_v=set()
    for v,video in enumerate(vids):
        path=ROOT/"pipeline_run"/"extracted"/(video+".snapshots.jsonl")
        if not path.exists():continue
        records=[json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]
        lookup={round(float(x["ts_sec"]),2):i for i,x in enumerate(records) if x.get("ts_sec") is not None}
        pages=r[r.v==v]
        previous=None
        for row in pages.itertuples():
            idx=lookup.get(round(row.t_sec,2))
            if idx is None or records[idx].get("event_type")!=row.event_type:
                previous=None
                continue
            matched_v.add(v)
            snap=records[idx]
            def slots(x):return {s["slot_idx"]:s for s in x.get("slots",[]) if s.get("slot_idx",0)>0}
            for s in slots(snap).values():
                if s.get("status")=="OCCUPIED" and s.get("tier_badge") in levels and (s.get("tier_badge_conf") or 0)>=.9:
                    pos=s["slot_idx"]-1
                    if 0<=pos<row.k_slots:
                        ident=getattr(row,f"slot{pos}_op_id")
                        badges.append((row.rid,s["tier_badge"],int(pd.notna(ident)),getattr(row,f"slot{pos}_tier"),getattr(row,f"slot{pos}_conf")))
            if previous is not None:
                last,j=previous
                if last.round==row.round and last.shop_level==row.shop_level and row.event_type=="manual_refresh" and idx>j:
                    ss=slots(records[j])
                    ids={k:s.get("id") for k,s in ss.items() if s.get("status")=="OCCUPIED" and s.get("id") in oid}
                    # Require visible page continuity and explicit transitions to EMPTY.
                    valid=(len(ids)==last.k_slots)
                    bought=set()
                    before=ss
                    for step in records[j+1:idx]:
                        if step.get("event_type") not in ("buy_only","duplicate_same_shop","freeze_toggle"):
                            valid=False
                            break
                        if step.get("round")!=row.round or step.get("shop_level")!=row.shop_level:
                            valid=False
                            break
                        after=slots(step)
                        for k,identity in ids.items():
                            if k not in before or k not in after:valid=False;break
                            a,b=before[k],after[k]
                            if b.get("status")=="OCCUPIED" and (b.get("id")!=identity or k in bought):valid=False
                            elif b.get("status")=="EMPTY" and k not in bought:
                                if step["event_type"]=="buy_only" and a.get("status")=="OCCUPIED" and a.get("id")==identity:bought.add(k)
                                else:valid=False
                            elif b.get("status") not in ("OCCUPIED","EMPTY"):valid=False
                        before=after
                    if valid:
                        pair_info[row.rid]=[(i,k in bought) for k,i in ids.items()]
                        for k in bought:purchases.append((row.up,oid[ids[k]]))
            previous=(row,idx)
    return pair_info,purchases,pd.DataFrame(badges,columns=["rid","badge","identified","tier","conf"]),len(matched_v)

@lru_cache(None)
def page_null(g,l):
    k=[3,4,4,5,5,5][l-1]
    m=(counts[start[g]:start[g]+sz[g]]+seen[g//2])[:,:l]
    w=copies[:l]
    total=m@w
    power=[np.ones(len(m))]+[(m@(w**d))/total**d for d in range(1,k+1)]
    e=[np.ones(len(m))]
    for j in range(1,k+1):
        e.append(sum((-1)**(d-1)*e[j-d]*power[d] for d in range(1,j+1))/j)
    distinct=math.factorial(k)*e[k]
    hyp=distinct.copy()
    for j in range(k):hyp*=total/(total-j)
    pairs=math.comb(k,2)
    return [np.mean(1-distinct),np.mean(1-hyp),np.mean(pairs*power[2]),np.mean(pairs*(m@(w*(w-1)))/(total*(total-1)))]

@lru_cache(None)
def card_p(g,l,i):
    elig=eligible[g]
    total=((counts[start[g]:start[g]+sz[g]]+seen[g//2])[:,:l])@copies[:l]
    if i in oid:
        j=oid[i]
        return elig[:,j]*copies[tiers[j]-1]/total if tiers[j]<=l else np.zeros_like(total)
    for t in [5,6]:
        if t<=l and i in diy_names(g//2,t):return copies[t-1]/total
    return np.zeros_like(total)

def pages(R,pair_info):
    R.add("## 3. Same-page duplicates")
    R.add("The unit is a complete page. Each cell averages the exact per-state result over tied addon masks and the pages actually seen. For independent draws, P(all distinct) = k! eₖ(p). Copy sampling without replacement multiplies that probability by Nᵏ/(N)ₖ. Both models use the undepleted pool and the distinct canonical DIY IDs seen in that video. The last column estimates a phenomenological proportional reduction in pages with duplicates, 1 − observed/independent. Negative estimates indicate excess duplicates.")
    nulls=np.array([page_null(row.g,row.shop_level) for row in r.itertuples()])
    rows=[]
    for name,flag in names.items():
        if name=="ALL":continue
        for l,q in list(r[r[flag]].groupby("shop_level"))+[(0,r[r[flag]])]:
            if l==0 and name=="ZM":pass
            elif name!="ZM" and l!=0:continue
            a,b,p,h=nulls[q.index].T
            e=estimate(a-q.same_page_has_dup,a,q.up)
            rows.append([name,l or "all",len(q),prop(q.same_page_has_dup.sum(),len(q)),vec([100*a.mean(),100*b.mean()]),f"{q.same_page_dup_pairs.mean():.3f} / {p.mean():.3f} / {h.mean():.3f}",pf(resid_test(q.same_page_has_dup,b,q.up)[3]),fmt(e,100),pf(e[3])])
    R.table(["Cohort","L","Pages","Any duplicate % [95%]","IID / hyper %","Pairs/page O / IID / hyper","p vs hyper (any)","Suppression % [95%]","p vs IID"],rows)
    R.add("## 4. Consecutive paid manual refreshes")
    R.add("Both pages meet the named cohort, are unfrozen, share the round and level, and lack a single-slot mutation. The incoming event is paid manual. An intervening exported transition disqualifies the pair. The previous page can be a round start. The null conditions on its actual IDs. For multiplicity m, expected multiset overlap is ΣᵢΣⱼ₌₁ᵐ P[Binomial(k,pᵢ) ≥ j]. The slot-hit null is Σ pᵢ over distinct previous IDs. This also checks the export’s “unbought” proxy separately against linked purchases.")
    t=r.merge(tr[["video_id","roll_idx","t_sec","transition_idx"]],on=["video_id","roll_idx","t_sec"],validate="one_to_one").sort_values("rid")
    slot_hits=c.groupby("rid").appeared_in_prev_unbought.sum()
    pairs=[]
    buyrows=[]
    for i in range(1,len(t)):
        row=t.iloc[i];last=t.iloc[i-1]
        if row.v!=last.v or row["round"]!=last["round"] or row.shop_level!=last.shop_level or row.transition_idx!=last.transition_idx+1 or row.event_type!="manual_refresh" or row.is_free_refresh or row.frozen_carryover or last.frozen_carryover or row.is_single_slot_mutate or last.is_single_slot_mutate:continue
        if not row.is_complete_roll or not last.is_complete_roll:continue
        prev=Counter(last.slot_op_ids.split("|"))
        new=set(row.slot_op_ids.split("|"))
        null=hit=0.
        for identity,m in prev.items():
            p=card_p(row.g,row.shop_level,identity)
            hit+=p.mean()
            null+=sum(binom.sf(j-1,row.k_slots,p).mean() for j in range(1,m+1))
        pairs.append(dict(i=i,up=row.up,l=row.shop_level,k=row.k_slots,obs=row.prev_roll_overlap_count,hit=slot_hits.at[i],ex=null,eh=hit,**{n:bool(row[f] and last[f]) for n,f in names.items()}))
        if i in pair_info:
            for identity,bought in pair_info[i]:
                ref=np.mean(1-(1-card_p(row.g,row.shop_level,identity))**row.k_slots)
                buyrows.append(dict(i=i,up=row.up,l=row.shop_level,buy=bought,hit=int(identity in new),ex=ref,**{n:bool(row[f] and last[f]) for n,f in names.items()}))
    d=pd.DataFrame(pairs);out=[]
    for name in list(names)[:-1]:
        base=d[d[name]]
        for l,q in [(0,base)]+(list(base.groupby("l")) if name=="ZM" else []):
            if q.empty:continue
            e=resid_test(q.obs,q.ex,q.up)
            sh=estimate(q.hit-q.k*q.eh,q.k,q.up)
            out.append([name,l or "all",len(q),f"{q.obs.mean():.3f} / {q.ex.mean():.3f}",fmt(e,1,3),pf(e[3]),f"{100*q.hit.sum()/q.k.sum():.2f} / {100*(q.k*q.eh).sum()/q.k.sum():.2f}",pf(sh[3])])
    R.table(["Cohort","L","Pairs","Multiset O / E","Excess [95%]","p","Slot hit O / E %","p"],out)
    z=pd.DataFrame(buyrows);out=[]
    if not z.empty:
        for name in list(names)[:-1]:
            q=z[z[name]].copy()
            if q.empty:continue
            for buy,a in q.groupby("buy"):
                e=resid_test(a.hit,a.ex,a.up)
                out.append([name,"bought" if buy else "observed unsold",a.i.nunique(),len(a),prop(a.hit.sum(),len(a)),f"{a.ex.mean()*100:.2f}",fmt(e,100),pf(e[3])])
            # Within-pair comparison controls previous shop and next refresh, offsets different card baseline hazards.
            q["res"]=q.hit-q.ex
            mix=q.groupby(["i","buy"]).res.mean().unstack()
            if set([True,False]).issubset(mix.columns):
                mix=mix.dropna()
                h=q.drop_duplicates("i").set_index("i").up.reindex(mix.index)
                e=resid_test(mix[True],mix[False],h)
                out.append([name,"bought − unsold",len(mix),"paired","—","—",fmt(e,100),pf(e[3])])
    R.table(["Cohort","Previous status","Linked pairs","Slot opportunities","ID reappears % [95%]","Expected %","Residual pp [95%]","p"],out)
    R.add("Selected purchases are endogenous. Linked effects cover only fully traceable built-in slots with consecutive occupied/empty observations. An unseen purchase between recorded frames remains possible.")
    return d

def equipment(R,d):
    R.add("## 6. Equipment in the dedicated item slot")
    size=np.bincount(normal.tier,minlength=7)[1:]
    pr={}
    for label,weights in [("chess",None),("item copies",itemcopies),("uniform",np.ones(6))]:
        if weights is None:pr[label]=cache[0];continue
        a=np.zeros((6,6))
        for l in levels:a[l-1,:l]=(size*weights)[:l]/(size*weights)[:l].sum()
        pr[label]=np.tile(a,(ng,1))
    tab=[]; models=[]
    for name,f in names.items():
        q=r[r[f]&r.item_id.notna()]
        y=tier_counts(q,"item_tier")
        pooled=y.reshape(ng,6,6).sum(0)
        pt=prob_table(y)
        models_for={**pr,"fixed":np.tile(pt,(ng,1))}
        for label,p in models_for.items():
            k=15 if label=="fixed" else 0
            llike=ll(y,p)
            exp=(y.sum(1)[:,None]*p).reshape(ng,6,6).sum(0)
            G=2*(special.xlogy(pooled,pooled/np.where(exp>0,exp,1))).sum()
            models.append([name,label,int(y.sum()),int(len(q)-y.sum()),f"{llike:.1f}",f"{2*k-2*llike:.1f}",f"{k*np.log(y.sum())-2*llike:.1f}",f"{G:.1f}",pf(stats.chi2.sf(G,15)) if k==0 else "fit"])
        if name in ("ZM","ALL"):
            for l in levels:
                a=q[q.shop_level==l]; n=len(a);ct=np.bincount(a.item_tier.astype(int),minlength=7)[1:]
                tab.append([name,l,n,vec(ct,0)," / ".join(prop(x,n) for x in ct[:l]),int(ct[l:].sum()),vec((pr["item copies"][l-1,:l])*100)])
    R.add("Raw item frequencies retain every identified item, including above-level IDs. Model scores and fits condition on tier ≤ L. Any above-level observation has zero unconditional likelihood under all three baseline mechanisms. Uniform means uniform over the 61 normal catalogue items eligible by level. The fresh item-copy model uses the official stock vector times item counts. The chess model excludes DIY. G compares pooled level totals with exposure-weighted predictions (nominal 15 df).")
    R.table(["Cohort","L","IDs","T1…T6 counts","Raw % [95%] T1…L","Above L","Item-copy prediction %"],tab)
    R.table(["Cohort","Tier model","In-support N","> L","log L","AIC","BIC","G","nominal p"],models)
    aff=[];chi=[];reps=[]
    item_index=items.set_index("itemId")
    for name,f in names.items():
        q=r[r[f]&r.item_id.notna()].copy()
        q["give"]=q.item_id.map(item_index.giveBondId)
        for subset,sub in [("all",q),("exact5, conf≥.90",q[(q.n_observed_core_bonds==5)&(q.item_conf>=.90)])]:
            if name not in ("ZM","ALL") and subset!="all":continue
            entries=[]
            for it in normal[normal.giveBondId.isin(core)].itertuples():
                a=sub[(sub.shop_level>=it.tier)&(sub.item_tier==it.tier)]
                ok=np.array([it.giveBondId in active[v] for v in a.v],bool)
                hit=(a.item_id==it.itemId).to_numpy()
                vals=[int(hit[~ok].sum()),int((~ok).sum()),int(hit[ok].sum()),int(ok.sum())]
                entries.append(vals)
                if name=="ALL" and subset=="all":
                    x,n,y,m=vals
                    aff.append([it.name,it.tier,f"{x}/{n}",prop(x,n),f"{y}/{m}",prop(y,m),pf(stats.fisher_exact([[x,n-x],[y,m-y]])[1])])
            x,n,y,m=np.sum(entries,axis=0)
            aff.append([name+" "+subset,"pooled",f"{x}/{n}",prop(x,n),f"{y}/{m}",prop(y,m),"—"])
        for tier,sub in q[q.item_tier.le(q.shop_level)].groupby("item_tier"):
            ns=normal[normal.tier==tier].itemId.tolist()
            oc=sub.item_id.value_counts().reindex(ns,fill_value=0).to_numpy()
            st,p=stats.chisquare(oc) if oc.sum() else (np.nan,np.nan)
            if name in ("ALL","ZM"):chi.append([name,int(tier),int(oc.sum()),len(ns),f"{st:.2f}",pf(p),f"{min(oc)}–{max(oc)}"])
        if name=="ALL":continue
        iq=r.loc[d.loc[d[name],"i"]].copy()
        prev=r.item_id.shift(1)
        iq=iq[iq.item_id.notna()&prev.loc[iq.index].notna()].copy()
        prev_t=r.item_tier.shift(1).reindex(iq.index).to_numpy(int)
        p=pr["chess"][iq.key,prev_t-1]/size[prev_t-1]
        item_prev=prev.loc[iq.index]
        p=np.where(item_prev.isin(normal.itemId),p,0)
        hits=(iq.item_id==item_prev).astype(int)
        e=resid_test(hits,p,iq.up)
        # Independent repeat given both observed tiers. This isolates within-tier ID selection.
        p2=(iq.item_tier.to_numpy()==prev_t)/size[prev_t-1]
        reps.append([name,len(iq),prop(hits.sum(),len(iq)),f"{100*p.mean():.2f}",f"{100*p2.mean():.2f}",fmt(e,100),pf(e[3]),pf(resid_test(hits,p2,iq.up)[3])])
    R.add("Bond eligibility uses the item’s giveBondId. Each denominator is an observed item of the same tier on a level capable of selling it. This controls tier mix. Pooled denominators sum item opportunities and can count one page several times. Exact-five rows are a smaller sensitivity sample. Itemwise Fisher p-values are descriptive and unadjusted.")
    R.table(["Item / cohort","Tier","Banned hits/N","% [95%]","Active hits/N","% [95%]","Fisher p"],aff)
    R.table(["Cohort","Tier","Normal IDs","Eligible IDs","Uniform χ²","Nominal p","Observed range"],chi)
    R.table(["Cohort","Paid pairs","Repeat % [95%]","Chess null %","Given tiers null %","Excess pp vs chess","p","p given tiers"],reps)
    exc=items[items.shopExcluded]
    R.add("Excluded catalogue items in all identified slots ("+str(r.item_id.notna().sum())+"). "+", ".join(f"{x.name} {int((r.item_id==x.itemId).sum())}" for x in exc.itertuples())+". The decoder’s candidate list and stock holdings constrain any zero-count conclusion.")
