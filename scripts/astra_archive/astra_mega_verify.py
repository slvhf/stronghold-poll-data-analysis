"""Pool counterfactuals, distinct-pair permutations and calibration. Called by astra_mega_cardwave.py."""
from astra_mega_cardwave import *
from itertools import combinations
from functools import lru_cache
from scipy.special import gammaln
HAM={'chess_item_5_07_e_a','chess_item_6_11_e_a'}
cp=col('is_complete_roll'); canon=c.op_id.str.match(r'^DIY:char_\d+_[a-z0-9]+$',na=False)
join=c.merge(r[['clean_roll_id','transition_idx']].assign(z=ix),on='clean_roll_id',validate='many_to_one')
vindex={v:int(V[j]) for j,v in enumerate(r.video_id)}
diy=c[canon&c.tier.isin([5,6])].groupby(['video_id','tier']).op_id.nunique().to_dict()
copies=np.array(list(spec['pool_copies_multi'].values()))
icopies=np.array(list(spec['item_pool_copies_multi'].values()))
def elementary(sums,k):
    e=[np.ones_like(sums[0])]
    for j in range(1,k+1):
        e.append(sum((-1)**(i-1)*sums[i-1]*e[j-i] for i in range(1,j+1))/j)
    return math.factorial(k)*e[k]
def pool_calibration():
    fresh=np.zeros((N,4)); chessprob=np.zeros((N,6)); noper=np.zeros((N,6))
    empirical=np.zeros((N,4))
    addon=spec['ban_rules']['drawableAddonBonds']; always=set(spec['ban_rules']['neverBannedAddonBonds'])
    options=[set(s)|always for s in combinations(sorted(addon),6)]
    for e,cat in enumerate(catalog):
        ops=[o for o,j in cat['chess'].items() if j['visible'] and not j['isDiy'] and not j['isGolden']]
        t=np.array([cat['chess'][o]['tier'] for o in ops]); bs=[set(cat['chess'][o]['bonds']) for o in ops]
        public=np.array([not (b&core) for b in bs]); aa=np.array([[bool(b&opt) for b in bs] for opt in options])
        sel=E==e
        for v,z in r[sel].groupby('video_id').groups.items():
            z=np.array(z); active=set(r.inferred_active_core_bonds.iat[z[0]].split('|'))
            fixed=np.array([bool(active&b&core) for b in bs]); di=np.array([diy.get((v,j),0) for j in range(1,7)])
            for fold in (0,1):
                train=z[(col('refresh_seq_in_match')[z]%2!=fold)&cp[z]&~col('is_special_refresh_suspected')[z]]
                ids=A[train][r[[f'slot{i}_conf' for i in range(5)]].to_numpy()[train]>=.90] if len(train) else []
                counts=pd.Series(ids,dtype=object).value_counts().reindex(ops,fill_value=0).to_numpy()
                penalty=(~aa[:,public])@counts[public]; state=(fixed|(aa[penalty==penalty.min()]&public))
                nt=np.stack([state[:,t==j].sum(1) for j in range(1,7)],axis=1)
                evalz=z[col('refresh_seq_in_match')[z]%2==fold]
                for lev in np.unique(L[evalz]):
                    idx=evalz[L[evalz]==lev]; k=K[idx[0]]; n=nt[:,:lev]+di[:lev]
                    w=copies[:lev]; tot=n@w; pp=n*w/tot[:,None]
                    chessprob[idx,:lev]=pp.mean(0); noper[idx]=nt.mean(0)
                    powers=[(n@(w.astype(float)**j))/tot.astype(float)**j for j in range(1,k+1)]
                    distinct=elementary(powers,k); fac=np.prod([tot/(tot-i) for i in range(k)],axis=0)
                    fresh[idx]=[1-distinct.mean(),math.comb(k,2)*powers[1].mean(),1-(distinct*fac).mean(),math.comb(k,2)*((n@(w*(w-1)))/(tot*(tot-1))).mean()]
    return fresh,chessprob,noper
def duplicate_section(fresh):
    para('## 3. Duplicate pages and distinct card pairs')
    para('Fresh baselines use version-specific visible cards, official four-player copies, supplied five-core inference, canonical DIY identities seen per match and the best-fitting legal addon masks. All 462 masks are scored on high-confidence cards from the opposite alternating-page half. Ties get equal weight. Fresh iid duplicate probability is 1 − k! eₖ(p). Copy sampling without replacement multiplies the all-distinct probability by Nᵏ/(N)ₖ. In a separate empirical baseline each video × level uses that cohort’s observed slot frequencies. Its plug-in iid prediction uses the page being tested, which biases collision probabilities up in small blocks. The conditional token-shuffle null corrects this exactly by conditioning on the observed finite token inventory. Both duplicate-page frequency and duplicate-pair count are tested.')
    rows=[]
    for name,mask in [('ZL',zl),('ZM',zm),('CB',cb)]:
        empirical=np.zeros((N,4))
        for g,idx in r[mask].groupby(G[mask]).groups.items():
            z=np.asarray(idx); counts=OC[z].sum(0); total=counts.sum(); k=K[z[0]]
            p=counts[counts>0]/total
            pw=[(p**j).sum() for j in range(1,k+1)]
            distinct=elementary(pw,k); fac=np.prod(total/(total-np.arange(k)))
            empirical[z]=[1-distinct,math.comb(k,2)*pw[1],1-distinct*fac,math.comb(k,2)*(counts@(counts-1))/(total*(total-1))]
        for cut,ok in [('all',np.ones(N,bool)),('852×480',r.video_resolution.eq('852x480')),('1280×720',r.video_resolution.eq('1280x720')),('conf≥.90',col('min_slot_conf')>=.90),('R1–7',R<=7),('R8–16',R>=8)]:
          for lev in [0,1,2,3,4,5,6]:
            z=ix[mask&ok&((L==lev) if lev else True)]
            if not len(z):continue
            vals=[]
            for i,y in enumerate([col('same_page_has_dup')[z],col('same_page_dup_pairs')[z]]):
                scale=100 if i==0 else 1
                est=estimate(y,np.ones(len(z)),U[z],scale)
                terms=[]
                for ex in [fresh[z,i],fresh[z,2+i],empirical[z,i],empirical[z,2+i]]:
                    d=estimate(y-ex,np.ones(len(z)),U[z],scale)
                    terms.append(f'{ex.mean()*scale:.3f} · {ci(*d[:3],3)} · {pstr(d[3])}')
                vals.append([name,cut,lev or 'all',len(z),('dup %','pairs/page')[i],ci(*est[:3],3),*terms])
                if name=='ZM' and cut=='all' and lev==0 and i==0:findings['dup']=(est,d)
            rows.extend(vals)
    table('Duplicate residuals · each model cell gives expectation, observed minus expectation [95%], p',['Cohort','Slice','L','Pages','Unit','Observed [95%]','Fresh iid','Fresh copies','Empirical iid','Exact token shuffle'],rows)

def bh(p):
    i=np.argsort(p); q=p.copy()
    q[i]=np.minimum(1,np.minimum.accumulate((p[i]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return q
def pair_section():
    # Count unordered distinct types across slot pairs. Preserve entire page for the between-page null.
    base=zm&(col('min_slot_conf')>=.85)
    operators=sorted({o for cat in catalog for o,a in cat['chess'].items() if a['visible'] and not a['isDiy'] and not a['isGolden']})
    enc={o:i for i,o in enumerate(operators)}; n=len(enc); D=n*n
    idx=np.array([[enc.get(o,-1) for o in row] for row in A])
    base &= (idx>=0).sum(1)==K
    tiers=np.array([next(cat['chess'][o]['tier'] for cat in catalog if o in cat['chess']) for o in operators])
    # Shared-bond labels vary by version only if data differ; mark any shared official bond.
    bs=[set.union(*(bondlist(o,e) for e in range(2))) for o in operators]
    ii,jj=np.triu_indices(n,1); pairs=ii*n+jj
    fam=[np.ones(len(ii),bool),tiers[ii]==tiers[jj],np.array([bool(bs[i]&bs[j]) for i,j in zip(ii,jj)])]
    rows=[]; top=[]
    for kind in ['same page','adjacent pages']:
        g=G if kind=='same page' else H
        z=np.flatnonzero(base); remap=np.full(N,-1); remap[z]=np.arange(len(z))
        s=idx[z].copy(); counts=np.zeros((len(z),n))
        for j in range(5):
            good=s[:,j]>=0; counts[np.flatnonzero(good),s[good,j]]+=1
        target=edges(1,H); target=target[base[target]&base[target-1]]
        tt=remap[target]; old=remap[target-1]
        left=[]; right=[]; weight=np.zeros(g.max()+1); expected=np.zeros(D)
        if kind=='same page':
            row,colidx=np.where(s>=0); token=s[row,colidx]
            ptr=np.full(s.shape,-1);ptr[row,colidx]=np.arange(len(row)); 
            for i,j in combinations(range(5),2):
                yes=s[:,j]>=0; left.extend(ptr[yes,i]);right.extend(ptr[yes,j])
            group=g[z[row]]; unit=np.arange(len(token))
        else:
            for i in range(5):
              for j in range(5):
                ok=(s[old,i]>=0)&(s[tt,j]>=0)
                left.extend(old[ok]*5+i);right.extend(tt[ok]*5+j)
            group=g[z];unit=np.arange(len(z)); token=s.ravel()
            weight=np.bincount(g[target],minlength=len(weight))
        l=np.asarray(left); rr=np.asarray(right); order=np.argsort(group,kind='stable'); sg=group[order]
        for block,idxs in pd.Series(np.arange(len(z))).groupby(g[z]).groups.items():
            a=counts[idxs]; total=a.sum(0); size=len(a)
            if kind=='same page':
                M=total.sum(); mult=sum(K[z[idxs]]*(K[z[idxs]]-1)/2)*2/(M*(M-1))
                expected+=(mult*np.outer(total,total)).ravel()
            elif size>=2 and weight[block]:
                expected+=(2*weight[block]*(np.outer(total,total)-a.T@a)/(size*(size-1))).ravel()
        def count(vec):
            x=vec[l]; y=vec[rr]
            return np.bincount(np.minimum(x,y)*n+np.maximum(x,y),minlength=D)[pairs]
        obs=count(token); ex=expected[pairs]; pos=ex>1e-9
        def statistic(hist,sel):return np.sum((hist[sel]-ex[sel])**2/ex[sel])
        rng=np.random.default_rng(99301); ref=np.zeros((999,len(ii)),np.int32)
        for t in range(len(ref)):
            perm=unit.copy();perm[order]=order[np.lexsort((rng.random(len(order)),sg))]
            vec=(token[perm] if kind=='same page' else s[perm].ravel())
            ref[t]=count(vec)
        for fn,sel in zip(('all','same tier','shared bond'),fam):
            valid=sel&pos; stat=statistic(obs,valid); null=((ref[:,valid]-ex[valid])**2/ex[valid]).sum(1)
            pv=(1+(null>=stat-1e-9).sum())/1000
            rows.append([kind,fn,int(valid.sum()),len(z) if kind=='same page' else len(target),f'{stat:.2f}',f'{null.mean():.2f}',pstr(pv)])
            if fn=='all':findings[kind]=pv
        # BH across every positive-support distinct pair; no observed-count preselection.
        p=(1+(ref[:,pos]>=obs[pos]).sum(0))/1000; q=bh(p)
        hit=np.flatnonzero(pos); ordertop=np.lexsort((-(obs[pos]-ex[pos])/np.sqrt(ex[pos]),p))
        for j in ordertop[:12]:
            k=hit[j]; top.append([kind,operators[ii[k]],operators[jj[k]],int(obs[k]),f'{ex[k]:.2f}',f'{np.quantile(ref[:,k],.025):.0f}–{np.quantile(ref[:,k],.975):.0f}',pstr(p[j]),pstr(q[j])])
        findings['fdr '+kind]=int((q<=.05).sum())
    para('The distinct-pair test counts unordered pairs of identified built-in IDs on complete ZM pages with minimum confidence ≥0.85. On a page, shuffle individual slot tokens across pages within video × level, holding page sizes fixed. Between adjacent pages, shuffle entire pages within video × level × round. The latter preserves contemporaneous tier, bond and duplicate structure. The global Pearson discrepancy uses exact finite-inventory expectations and 999 joint shuffles. Pair p values are one-sided enrichment tests with BH across all positive-support pairs for that design. At this permutation depth an individual null interval is predictive and sparse-pair BH has limited resolution.')
    table('Distinct-pair global permutation tests',['Window','Family','Pairs tested','Pages/windows','Pearson','Null mean','Perm p'],rows)
    table('Largest pair enrichments · ties ordered by standardized excess',['Window','A','B','Obs','Expected','95% null count','Perm p','BH q'],top)

def era_test(y,den,eligible):
    # Direct standardization to pooled level composition, using the same weights in both eras.
    exposure=np.bincount(L[eligible],weights=den[eligible],minlength=7)
    total=0.; f=np.zeros(UCOUNT); mask=np.zeros(UCOUNT,bool); norms=0.
    for lev in range(1,7):
        a=eligible&(L==lev)&E; b=eligible&(L==lev)&~E
        if not den[a].sum() or not den[b].sum():continue
        x,h,m=ratio_parts(y[a],den[a],U[a]); v,j,n=ratio_parts(y[b],den[b],U[b])
        weight=exposure[lev]; total+=weight*(x-v); f+=weight*(h-j); norms+=weight;mask|=m|n
    return interval(100*total/norms,100*f/norms,mask)
def items_audit():
    para('## 4. Equipment eligibility, odds and round drift')
    para('The candidate scan traverses every entry of both official items.json files. The model uses non-golden, visible, non-excluded base IDs, removes both named hammer variants and weights each remaining ID by its tier cap. Fresh shares divide the sum of eligible tier weights by total eligible weight through L. GOF uses a nominal multinomial Pearson test within each level. Residual intervals cluster by uploader. Unknown remaining inventories and leader effects can produce real departures from fresh odds.')
    lookup=np.zeros((2,7,6)); faction=np.zeros((2,7)); rows=[]; scan=[]; summary=[]; drift=[]
    for e,cat in enumerate(catalog):
        items=cat['items']; norm={o:j for o,j in items.items() if not j['isGolden'] and not j['hideInShop'] and not j['shopExcluded'] and o not in HAM}
        for l in range(1,7):
            ok=[j for j in norm.values() if 1<=j['tier']<=l]; mass=np.bincount([j['tier']-1 for j in ok],minlength=6)*icopies
            lookup[e,l]=mass/mass.sum()
            faction[e,l]=sum(icopies[j['tier']-1] for j in ok if j.get('giveBondId') in core)/mass.sum()
        cnt=r.loc[E==e,'item_id'].value_counts()
        for o,j in items.items():
            eligible_level=(E==e)&(I>=0)&(L>=j['tier'])
            nt=np.sum(eligible_level&(IT==j['tier']))
            # Marginal per-tier upper CI is meaningful only for ordinary in-tier exposure.
            role='golden' if j['isGolden'] else ('declared excluded' if j['shopExcluded'] or j['hideInShop'] else ('hammer' if o in HAM else 'ordinary'))
            obs=int(cnt.get(o,0)); scan.append((e,o,role,j['tier'],obs,nt))
        for role in ('golden','declared excluded','hammer','ordinary'):
            rs=[v for v in scan if v[0]==e and v[2]==role]
            summary.append([era_names[e],role,len(rs),sum(v[4]==0 for v in rs),sum(v[4] for v in rs),', '.join(v[1] for v in rs if v[4]==0) if role in ('ordinary','hammer') else 'see inventory below'])
    ip=lookup[E.astype(int),L]
    for name,mask in [('all',np.ones(N,bool)),('ZM',zm),('ZL',zl)]:
      for l in range(1,7):
        z=ix[mask&(L==l)&(I>=0)&(IT>=1)&(IT<=L)]; t=IT[z]; p=ip[z].mean(0)[:l]
        obs=np.bincount(t,minlength=7)[1:l+1]; ex=p*len(z)
        chis=((obs-ex)**2/ex).sum()
        pv=stats.chi2.sf(chis,l-1) if l>1 else np.nan
        residuals=[ci(*estimate((t==k)-ip[z,k-1],np.ones(len(z)),U[z],100)[:3],2) for k in range(1,l+1)]
        rows.append([name,l,len(z),int((mask&(L==l)&(I>=0)&(IT>L)).sum()),'/'.join(f'{q:.2f}' for q in 100*obs/len(z)),'/'.join(f'{q:.2f}' for q in 100*p),' / '.join(residuals),pstr(pv)])
    table('Fresh item-copy law by level',['Cohort','L','In support','Above L','Observed % T1…L','Model %','Residual pp [95%]','GOF p'],rows)
    table('Inventory coverage across both eras',['Patch','Family','IDs','Zero IDs','Draws','Zero ordinary/hammer IDs'],summary)
    inv=[]
    for a,b in zip(sorted(scan[:len(catalog[0]['items'])],key=lambda x:x[1]),sorted(scan[len(catalog[0]['items']):],key=lambda x:x[1])):
        assert a[1]==b[1]
        inv.append([a[1],a[3],a[2],a[4],a[5],b[2],b[4],b[5],wil(b[4],b[5]) if b[2] in ('hammer','ordinary') and b[4]==0 else '—'])
    table('All official item records · exposure is recognized in-tier draws at a sufficient level',['Item','Tier','Pre classification','Pre N','Pre exposure','Post classification','Post N','Post exposure','Post 0/N Wilson %'],inv)
    f=np.array([bool(catalog[int(e)]['items'].get(o,{}).get('giveBondId') in core) for e,o in zip(E,r.item_id)])
    keep=zm&(I>=0)&(IT>=1)&(IT<=L)
    for rd in range(1,17):
        z=ix[keep&(R==rd)]
        row=[rd,len(z)]
        for y,ref in [(IT>=5,ip[:,4:].sum(1)),(f,faction[E.astype(int),L])]:
            obs=estimate(y[z],np.ones(len(z)),U[z],100)
            diff=estimate(y[z]-ref[z],np.ones(len(z)),U[z],100)
            row += [ci(*obs[:3],2),ci(*diff[:3],2)]
        drift.append(row)
    table('Round-by-round equipment mix · differential versus fresh odds at actual levels',['Round','ZM items','T5+6 %','Δ pp [95%]','Core-affiliated %','Δ pp [95%]'],drift)
    slopes=[]
    for name,y in [('high tier',IT>=5),('core affiliated',f)]:
        n=np.bincount(G[keep],minlength=max(G)+1)
        rr=R-blocksums(R,G,keep)[G]/np.maximum(1,n[G]); yy=y-blocksums(y,G,keep)[G]/np.maximum(1,n[G])
        val=estimate((rr*yy)[keep],(rr**2)[keep],U[keep],100)
        slopes.append([name,ci(*val[:3],3),pstr(val[3])])
    table('Within-video, within-level trend in percentage points per round',['Target','Slope [95%]','p'],slopes)
    para('Only offers are observed. The trends estimate the change in displayed composition at a fixed level. A stock-depletion rate would additionally require acquisitions, sales, merges and inventories of all four players.')
    findings['zero']=[(era_names[e],o,int(ct)) for e,o,role,t,ct,nt in scan if role=='ordinary' and ct==0]
    findings['hammer']=[(era_names[e],o,ct,nt) for e,o,role,t,ct,nt in scan if role=='hammer']
    return ip
def other_audits(chessprob,noper,ip):
    para('## 5. Patch, image quality and special offers')
    rows=[]; eligible=zm&(I>=0)&(IT>0)&(IT<=L)
    for k in range(1,7):
        v=era_test(TC[:,k-1],TC.sum(1),zm&(L>=k)); rows.append(['chess T'+str(k),ci(*v[:3],3),pstr(v[3])])
        v=era_test((IT==k)*1.,np.ones(N),eligible&(L>=k));rows.append(['item T'+str(k),ci(*v[:3],3),pstr(v[3])])
    v=era_test(col('same_page_has_dup'),np.ones(N),zm);rows.append(['duplicate page',ci(*v[:3],3),pstr(v[3])])
    for key in ('ID overlap','cross slot','item ID'):
        v=findings['era',key];rows.append(['VLR paid lag-1 '+key,ci(*v[:3],3),pstr(v[3])])
    q=bh(np.array([float(z[2]) if z[2]!='—' else 1 for z in rows]))
    table('Post minus pre · level-standardized ZM shares among eligible levels, and within-round paid lag excess interaction',['Endpoint','Difference [95%]','p','BH q (rounded p)'],[v+[pstr(qi)] for v,qi in zip(rows,q)])
    para('Compositional tests condition on levels where the tier can occur. Level weights are the pooled exposures. The lag interactions compare each era’s block-centered excess in its observed pair mix. Patch includes a roster change. Compatibility with zero in a difference interval permits pooling as a descriptive precision choice. It does not establish equivalence at a pre-specified tolerance.')
    res=[]
    for name,mask in [('all',np.ones(N,bool)),('852×480',r.video_resolution.eq('852x480')),('1280×720',r.video_resolution.eq('1280x720'))]:
      for cut in (0,.7,.85,.92):
       for group,valid in [('complete',cp),('ZM',zm)]:
        z=ix[mask&valid&(col('min_slot_conf')>=cut)]
        row=[name,cut,group,len(z)]
        for k in (3,6):
            zz=z[L[z]>=k]; den=TC[zz].sum(1)
            val=estimate(TC[zz,k-1]-den*chessprob[zz,k-1],den,U[zz],100)
            row += [ci(*val[:3],2),pstr(val[3])]
            if cut==0 and name=='1280×720' and group=='complete':findings['image',k]=val
        res.append(row)
    table('Image-quality residual from fresh match-conditioned chess odds · eligible levels',['Resolution','Min conf','Cohort','Pages','T3 pp [95%]','p','T6 pp [95%]','p'],res)
    measured=[]; ident=join.op_id.notna().to_numpy(); drawrow=join.z.to_numpy(); drawtier=join.tier.fillna(0).to_numpy(int)
    badge=join.badge_tier.fillna(0).to_numpy(int)
    for resolution in ('852x480','1280x720'):
      image=col('video_resolution')==resolution
      for threshold in (0,.70,.85,.92):
        selected=image & ((col('min_slot_conf')>=threshold) if threshold else True)
        for label,truth,has in [('recognized identity',drawtier,ident),('independent badge',badge,badge>0)]:
            values=[]
            for k in (3,6):
                good=selected[drawrow]&has&(truth>0)&(L[drawrow]>=k)
                z=drawrow[good]; yy=(truth[good]==k).astype(float); shown=cp[z]
                val=contrast(yy*shown,shown,yy,np.ones(len(z)),U[z],100)
                values.extend([len(z),ci(*val[:3],3)])
                if threshold==0 and resolution=='1280x720' and label=='recognized identity':findings['selection',k]=val
            measured.append([resolution,threshold,label,*values])
    table('Complete-page selection itself · complete minus all decoded draws at the indicated threshold',['Resolution','Min conf','Tier source','T3 eligible draws','T3 Δ pp [95%]','T6 eligible draws','T6 Δ pp [95%]'],measured)
    para('This second image-quality comparison measures the selection contrast directly, with common uploader clustering for its nested samples. Independent badge rows use only populated badge_tier entries. A missing badge cannot validate an identity-derived tier. Neither estimand alone measures OCR error against ground truth.')
    para('Image-quality contrasts combine recognition, coverage and genuine differences in match composition. The official chess tier attached to a recognized identity is not an independent image label. Over-level events in broad complete pages are retained here.')
    mir=[]; slots=[]
    for label,select in [('latched',col('mira_ge100_latched')),('readable ≥100',col('mira_layers_obs')>=100),('latched, currently unreadable/below',col('mira_ge100_latched')&~(col('mira_layers_obs')>=100))]:
      for ev in ['manual_refresh','free_refresh','round_start']:
        z=ix[select&(col('event_type')==ev)&cp&~col('frozen_carryover')&(col('num_frozen_slots')==0)&(L>=2)]
        eq=T[z]==L[z,None]; anyhit=eq.any(1); last=eq[np.arange(len(z)),K[z]-1]
        share=eq.sum(1)/K[z]; unif=estimate(last-share,np.ones(len(z)),U[z],100)
        mir.append([label,ev,len(z),len(set(V[z])),int(anyhit.sum()),wil(anyhit.sum(),len(z)),int(last.sum()),wil(last.sum(),len(z)),ci(*unif[:3],2),pstr(unif[3])])
        if label=='readable ≥100' and ev=='round_start':findings['mira']=(int(last.sum()),len(z),int(anyhit.sum()))
        if label=='latched' and ev=='round_start':findings['latch']=(int(last.sum()),len(z),int(anyhit.sum()))
        slots.append([label,ev,*[wil(eq[K[z]>j,j].sum(),(K[z]>j).sum()) for j in range(5)]])
    table('Miracle threshold · L≥2, complete, no flagged freeze; event_type strata',['Layer evidence','Event','N','Videos','Any tier=L','Any % Wilson','Last tier=L','Last % Wilson','Last minus uniform pp [cluster CI]','p'],mir)
    table('Miracle · exact-tier rate by left-to-right physical chess slot, Wilson % [95%]',['Layer evidence','Event','0','1','2','3','4'],slots)
    para('Wilson intervals describe observed proportions and do not account for clustering. Clustered last-minus-random-position contrasts use within-page symmetry. Any tier=L can occur naturally. Counterexamples to a literal guarantee in the latched sample must be distinguished from directly readable layers. Conditional on all slots and the timing flags, the data identify visible position more readily than whether the server injected a card on a particular refresh.')
    special=[]; positions=[]
    for key,mask in [('after Lingzhi',col('after_buy_lingzhi')),('free event',col('event_type')=='free_refresh'),('flagged free',col('is_free_refresh')),('shop-modifying band',col('band_modifies_shop'))]+[(b,r.band_hint_id.eq(b).to_numpy()) for b in sorted(r.loc[r.band_modifies_shop,'band_hint_id'].dropna().unique())]:
        z=ix[mask&cp&~col('frozen_carryover')]; row=[key,int(mask.sum()),len(z)]
        high=TC[:,4:].sum(1)/K; over=(T>L[:,None]).any(1); same=col('suspected_all_same_bond_refresh')
        dens=(BC.max(1)/K); active=col('slot_matches_active_bond_frac').astype(float)
        target=[high,over,same,dens,active]
        for x in target:
            ok=zm&~mask&np.isfinite(x); lr=L*17+R; nn=np.bincount(lr[ok],minlength=max(lr)+1); neutral=blocksums(x,lr,ok)/np.maximum(1,nn)
            zz=z[(nn[lr[z]]>0)&np.isfinite(x[z])]
            val=estimate(x[zz]-neutral[lr[zz]],np.ones(len(zz)),U[zz],100)
            row.append(f'{len(zz)} · '+ci(*val[:3],2))
        special.append(row)
        ps=[]
        for j in range(5):
            zz=z[K[z]>j]; ps.append(wil((T[zz,j]==L[zz]).sum(),len(zz))+' / '+wil((T[zz,j]>L[zz]).sum(),len(zz)))
        # Lingzhi selects operators matching active bonds, inspect per-position labels where available.
        active_by=[]
        for j in range(5):
            d=join[(join.z.isin(z))&(join.slot_idx==j)].slot_matches_active_bond.dropna()
            active_by.append(str(len(d))+' · '+wil(d.astype(float).sum(),len(d)))
        positions.append([key,'tier=L / tier>L',*ps]);positions.append([key,'active bond',*active_by])
    table('Special refreshes · matched L × round ordinary ZM reference; cells give usable N and difference pp [95%]',['Exposure','Flagged','Complete unfrozen','High-tier density','Above-level page','Same-bond flag','Max bond density','Active-bond density'],special)
    table('Special-event position profiles · observed % [Wilson 95%]',['Exposure','Measure','0','1','2','3','4'],positions)
    para('Band identity does not establish activation of a command. after_buy_lingzhi is a temporal proxy. A position profile describes all visible cards including natural draws. Active-bond comparisons use only observed active-bond annotations. The same-bond flag itself depends on decoded card composition.')
    diyrows=[]
    for tier in (5,6):
        d=join[canon.to_numpy()&(join.tier==tier)]
        strength=d[d.conf>=.9]; seen=strength.groupby('video_id').op_id.nunique()
        for nm,mask in [('all decoded',np.ones(N,bool)),('ZM',zm)]:
            dd=d[d.z.map(lambda z:bool(mask[z] and L[z]>=tier))]
            built=join[join.op_id.isin(set().union(*[set(cat['chess']) for cat in catalog]))&(join.tier==tier)&(join.shop_level>=tier)]
            z=built.z.to_numpy(); z=z[mask[z]]; chosen=np.array([diy.get((r.video_id.iat[i],tier),0) for i in z])
            dy=np.bincount(U[dd.z.to_numpy(int)],minlength=UCOUNT)
            row=[tier,nm,len(dd),len(z),len(d),len(strength),int((seen>2).sum()),int(seen.max()) if len(seen) else 0]
            for count in (chosen,np.full(len(chosen),2)):
                exposure=clusters(count/np.maximum(1,noper[z,tier-1]),U[z])
                w=estimate(dy,exposure,np.arange(UCOUNT),copies[tier-1])
                row.append(ci(*w[:3],2))
            diyrows.append(row)
    table('DIY stock sensitivity · effective copies under assumed selected-slot denominator',['T','Cohort','Canonical hits','Built-in hits','All canonical at T','Conf≥.90','Videos >2 high-conf IDs','Max distinct','Assume seen slots [95%]','Assume 2 each [95%]'],diyrows)
    para('The sensitivity ratio divides canonical DIY draws by expected equal-weight draws, summed over observed built-in tier-t draws times assumed selections / inferred eligible built-ins. It scales the ratio by official tier copies. Selection inferred from the same video is truncated by visibility. Unknown selections, team composition, OCR aliases and depletion are confounded with weight. Neither stock ownership nor the absolute per-card copy count is identified from these marginal rates.')

def verify():
    fresh,chessprob,noper=pool_calibration()
    duplicate_section(fresh); pair_section()
    ip=items_audit();other_audits(chessprob,noper,ip)
    para('## 6. Evidence boundary and simulator decisions')
    ev=tr.event_type.value_counts()
    table('Transition evidence supplied in Parquet',['Event','Rows'],[[x,int(ev.get(x,0))] for x in ['manual_refresh','free_refresh','round_start','level_up_expand','buy_only','freeze_toggle']])
    para('Purchase-conditioned chess or equipment recurrence is unidentifiable in this export. slot_empty_mask describes a snapshot. An empty slot on a new page does not identify a purchase from the preceding page. appeared_in_prev_unbought and item_repeat_prev1 are derived appearance flags. There is no equipment-ID, equipment freeze or equipment purchase column in the transition file. The chess freeze slice and item-only mutation slice report the measurable proxies. Treating all unlabelled cards as unbought would assign a false exposure.')
    para('The numerical evidence favors modeling shop draws through GameData eligibility, stock and documented command/threshold effects. Do not add a hidden pack table or previous-two refresh weight to JS or C++ on this evidence. A cross-position repeat is less susceptible to a fixed frozen slot, but duplicate identities elsewhere, page selection, changing inventories, purchases and video recognition still affect it. The permutation removes constant block composition under exchangeability. It cannot undo time-varying recognition and sampling, nor recover the four-seat inventories.')
    para('Current JS server/match/pool.js rollItem and native src/match/coop4/shared_pool.cpp SharedChessPool::roll_item already sample by remaining item copies. The checked-out economy and prep code supports last-position targeting in native, and JS dispatches miraShip with a placement context. The old spec snapshot’s item weighting description is stale. No newly confirmed shared implementation divergence follows from the repeat statistics. Both hammer variants have zero observations in both eras. The post-patch items.json explicitly excludes them, while the pre-patch table leaves them eligible. Every other ordinary base ID appears in each era. The pre-patch flags warrant a historical eligibility check; current-version shared logic needs no new exclusion on these data. Fresh-copy model residuals alone do not identify an alternative code path.')
    para('Detection/selection matters. Complete-page, one-slot mutation, suspected all-same-bond and over-level filters use shop outcomes. Filtering observed order and then shuffling pages estimates conditional exchangeability of the retained pages. Intervals are pointwise. Only the stated BH families control multiplicity. Long-lag and rare 720p/three-page conditions can have wide intervals.')
    para('## Reproducibility')
    import scipy,sklearn,pyarrow
    para('Run from scratch with \x60python -B astra_mega_cardwave.py\x60 beside \x60astra_mega_verify.py\x60. It writes this report after completing all sections. ARKNIGHTS_VERSIONS can point to another copy of the two official version directories. No captures, external network, repository writes, fitted model files or simulation runs are required. Data digests and numerical library versions identify this run.')
    para(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}, PyArrow {pyarrow.__version__}.')
    paths=[DATA/(x+'_clean.parquet') for x in ['rolls_raw','card_draws','all_transitions']]+[ROOT/'v3_1_1_shop_spec.json',DATA/'cleaning_report.json']+[VERS/v/(f+'.json') for v in era_names for f in ['chess','items','bonds','config']]
    table('Input SHA-256',['Input','SHA-256'],[[p.parent.name+'/'+p.name,hashlib.sha256(p.read_bytes()).hexdigest()] for p in paths])
    info=read(DATA/'cleaning_report.json')
    inv=[]
    for key,mask in [('All',np.ones(N,bool)),('Pre',~E),('Post',E),('1280×720',r.video_resolution.eq('1280x720')),('852×480',r.video_resolution.eq('852x480')),('Complete',cp),('CB',cb),('ZM',zm),('ZL',zl),('known band ZM',col('is_known_band_zero_mira_roll')),('Mira latched',col('mira_ge100_latched'))]:
        z=ix[mask]; inv.append([key,len(z),len(set(V[z])),len(set(U[z])),(I[z]>=0).sum()])
    table('Dataset accounting',['Cut','Refreshes','Video IDs','Uploaders','Item IDs present'],inv)
    para(f"QC accepted {info['videos']['accepted_videos']} videos. {len(r)} refreshes, {len(c)} exploded rows and {len(tr)} transitions contribute different units. {col('same_round_as_prev').sum()} rows carry the same-round flag. Primary lag tables enforce additional chronology and cohort restrictions.")
    cross=findings['STRICT_CLEAN cross slot']; item=findings['STRICT_CLEAN item ID']; hi=findings['STRICT_720P item ID']; pc=findings['score']
    n0=findings['forecast',0,0];n1=findings['forecast',0,1];n2=findings['forecast',0,2]
    headline.extend(['## Executive summary · 结论',
        f'在 {N:,} 次刷新、{len(set(V))} 个视频对局、{len(set(U))} 位上传者中，同局同店级同回合内打乱顺序后，严格样本跨槽同干员的 lag-1 超额为 **{ci(*cross[3:6],3)} 个百分点**。装备同 ID 的超额为 **{ci(*item[3:6],3)} 个百分点**，720 高度子样本为 {ci(*hi[3:6],3)}。区间均为 95%。这些是保留页面内的时序关联，录像不能单独确定服务端机制。',
        f'For a level-eligible built-in identity, the observed next-page chance after 0, 1 or ≥2 copies in the preceding two pages is **{n0[1]:.2f}%, {n1[1]:.2f}%, {n2[1]:.2f}%**. The corresponding order-centered shifts are {n0[4]:+.2f}, {n1[4]:+.2f}, {n2[4]:+.2f} pp. These are candidate-weighted rates across eligible identities. The interval table below and the named-target section show the support for applying them. Adding recent-page features to the online baseline changes held-out log loss by {ci(*pc[:3],6)} nats per candidate in the gain direction.',
        f"Distinct pair global permutation p values are {pstr(findings['same page'])} on a page and {pstr(findings['adjacent pages'])} between two pages. BH at 5% selects {findings['fdr same page']} and {findings['fdr adjacent pages']} enriched pairs respectively. This audit supplies no identified server rule for selecting hidden packs.",
        f"At round start the last visible chess slot matches shop tier on {findings['mira'][0]}/{findings['mira'][1]} complete unfrozen L≥2 pages with ≥100 readable layers and {findings['latch'][0]}/{findings['latch'][1]} with the threshold latched. The layer strata and exact criteria matter when interpreting a guarantee.",
        '### 实用查表 · Next-page probability by horizon',
        '| Future page | Prior copies | Candidate opportunities | Observed % [95%] | Within-round shift pp [95%] | Order p |\n| --- | --- | --- | --- | --- | --- |'])
    forecast=[]
    for h in (0,1,2):
        for b in (0,1,2):
            n,x,lo,hi,d,l,u,p=findings['forecast',h,b]
            forecast.append(f"| t{('','+1','+2')[h]} | {('0','1','≥2')[b]} | {n:,} | {ci(x,lo,hi)} | {ci(d,l,u)} | {pstr(p)} |")
    headline[-1]+='\n'+'\n'.join(forecast)
    headline.append('Each horizon starts from the same two observed pages. Longer horizons retain fewer uninterrupted clean sequences. Heterogeneity, changing eligible targets and future sequence selection affect comparisons across rows. The retrospective order null and the implementable online posterior are reported separately in §2.')
    s=lag_results['STRICT_CLEAN','VLR','1','same slot']; allitem=findings['ALL_PAID item ID']; era=findings['era','item ID']; dup,sh=findings['dup']
    headline.extend(['### What changed since Wave 1',
        f'**Slot persistence.** Strict same-position identity repeat exceeds the exact within-round null by {ci(*s[3:6],3)} pp, while cross-position repeat differs by {ci(*cross[3:6],3)} pp. Positional persistence survives the height-720 filter. Unflagged carryover, recognition and slot-specific behavior remain observationally confounded.',
        f'**Equipment.** Paid pairs show {allitem[1]:.3f}% same-ID repeats against {allitem[2]:.3f}% after within-round shuffling, an excess of {ci(*allitem[3:6],3)} pp. The strict-sample estimate has similar magnitude and lower precision. The post-minus-pre paid excess is {ci(*era[:3],3)} pp. Pooling supplies an average across differing eras. A universal 35–45% bonus is unsupported.',
        f'**Duplicates.** ZM duplicate pages occur at {ci(*dup[:3],3)}%. Their excess against the exact empirical token shuffle is {ci(*sh[:3],3)} pp. The same observations can exceed fresh copy-without-replacement odds and fall below an empirical-margin reference. The null choice changes the conclusion.',
        f'**Resolution.** At native 1280×720, selecting complete pages changes recognized T3 and T6 shares by {ci(*findings["selection",3][:3],3)} and {ci(*findings["selection",6][:3],3)} pp respectively at eligible levels. The fresh-law residual and the independent-badge coverage appear separately in §5.',
        '**Other laws.** Both hammer variants remain unseen. Every other ordinary equipment ID appears in each era. The fresh-copy tier formula misses the ZM equipment mix at L2 and L3. The directly readable Miracle threshold strongly favors the last chess slot, with observed round-start exceptions. No video has more than two distinct high-confidence canonical DIY identities of one tier. Four-seat ownership, the number selected and absolute stock remain unresolved.'])



