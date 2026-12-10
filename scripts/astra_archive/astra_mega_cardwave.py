"""Run with python -B astra_mega_cardwave.py. All output is written next to this file."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from collections import defaultdict
import hashlib, json, math, sys
import numpy as np
import pandas as pd
from scipy import stats, special, optimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset_mega'
VERS=Path(os.environ.get('ARKNIGHTS_VERSIONS',r'data/game_spec'))
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
spec=read(ROOT/'v3_1_1_shop_spec.json')
era_names=['act3autochess-v3_1','act3autochess-v3_1_1']
catalog=[{s:read(VERS/v/(s+'.json')) for s in ('items','chess','bonds','config')} for v in era_names]
r=pd.read_parquet(DATA/'rolls_raw_clean.parquet').sort_values(['video_id','refresh_seq_in_match']).reset_index(drop=True)
c=pd.read_parquet(DATA/'card_draws_clean.parquet')
tr=pd.read_parquet(DATA/'all_transitions_clean.parquet')
r=r.merge(tr[['video_id','roll_idx','transition_idx']],on=['video_id','roll_idx'],how='left',validate='one_to_one')
assert r.transition_idx.notna().all()
N=len(r)
def col(k):return r[k].to_numpy()
def factor(k):return pd.factorize(k,sort=True)[0]
V=factor(r.video_id); U=factor(r.uploader); L=col('shop_level'); R=col('round'); E=col('version_hint')==era_names[1]
G=factor(pd.MultiIndex.from_arrays([V,L])); H=factor(pd.MultiIndex.from_arrays([V,L,R]))
K=col('k_slots'); dt=col('dt_since_prev_refresh'); ix=np.arange(N); trans=col('transition_idx')
height=r.video_resolution.str.extract(r'x(\d+)$')[0].astype(float).to_numpy()
paid=(col('event_type')=='manual_refresh')&~col('is_free_refresh')&~col('frozen_carryover')&(col('num_frozen_slots')==0)&~col('is_single_slot_mutate')
zm=col('is_zero_mira_strict_roll'); zl=col('is_zero_lingzhi_zero_mira_roll'); cb=col('is_clean_baseline_roll')
strict=zm&(dt>=2)&(col('min_slot_conf')>=.85)
tier_ok=~col('mira_active_any')&~col('lingzhi_possible')
bond_ok=~col('suspected_all_same_bond_refresh')&~col('lingzhi_possible')
A=r[[f'slot{j}_op_id' for j in range(5)]].fillna('').to_numpy()
T=r[[f'slot{j}_tier' for j in range(5)]].fillna(0).to_numpy(int)
oids=sorted(set(A.ravel())-{''}); od={o:i for i,o in enumerate(oids)}
S=np.array([[od.get(o,-1) for o in row] for row in A],dtype='int16')
def multi(s,n):
    out=np.zeros((N,n),np.int8)
    for j in range(s.shape[1]):
        ok=s[:,j]>=0
        np.add.at(out,(ix[ok],s[ok,j]),1)
    return out
OC=multi(S,len(od))
itemids=sorted(set(r.item_id.dropna())|{o for cat in catalog for o,i in cat['items'].items() if not i['isGolden']})
iid={o:j for j,o in enumerate(itemids)}
I=r.item_id.map(iid).fillna(-1).to_numpy(int)
IT=r.item_tier.fillna(0).to_numpy(int)
core=set(spec['ban_rules']['drawableCoreBonds']); bonds=sorted({b for cat in catalog for b in cat['bonds']})
binfo=c.dropna(subset=['op_id','op_bonds']).groupby('op_id').op_bonds.agg(lambda a:a.value_counts().index[0]).to_dict()
def bondlist(o,e):
    ch=catalog[e]['chess'].get(o)
    return set(ch['bonds']) if ch else set(str(binfo.get(o,'')).split('|'))-{''}
maps=[np.array([[b in bondlist(o,e) for b in bonds] for o in oids],dtype=np.int8) for e in range(2)]
BC=np.zeros((N,len(bonds)),np.int8)
for e in range(2): BC[E==e]=OC[E==e]@maps[e]
TC=np.column_stack([(T==j).sum(1) for j in range(1,7)])
UCOUNT=U.max()+1
OUT=[]; headline=[]; findings={}; tables={}
def para(s):OUT.extend([s,''])
def table(title,headers,rows):
    para('### '+title)
    lines=['| '+' | '.join(str(x) for x in row)+' |' for row in [headers,['---']*len(headers),*rows]]
    OUT.extend(lines+[''])
def pstr(p):return '—' if not np.isfinite(p) else f'{p:.3g}'
def ci(x,lo,hi,d=3):return '—' if not np.isfinite(x) else f'{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'
def clusters(x,u):return np.bincount(u,weights=x,minlength=UCOUNT)
def ratio_parts(a,b,u):
    aa,bb=clusters(a,u),clusters(b,u)
    if bb.sum()<=0:return np.nan,np.zeros(UCOUNT),bb>0
    q=aa.sum()/bb.sum()
    return q,(aa-q*bb)/bb.sum(),bb>0
def interval(point,inf,mask):
    m=int(mask.sum())
    if m<2 or not np.isfinite(point):return point,np.nan,np.nan,np.nan
    se=np.linalg.norm(inf)*np.sqrt(m/(m-1))
    err=stats.t.ppf(.975,m-1)*se
    p=2*stats.t.sf(abs(point)/se,m-1) if se>0 else (1 if abs(point)<1e-12 else 0)
    return point,point-err,point+err,p
def estimate(a,b,u,scale=1):
    a,b=np.broadcast_arrays(a,b); q,f,m=ratio_parts(a,b,u)
    return interval(q*scale,f*scale,m)
def contrast(a,b,h,k,u,scale=1):
    x,f,m=ratio_parts(a,b,u); y,g,n=ratio_parts(h,k,u)
    return interval((x-y)*scale,(f-g)*scale,m|n)
def wil(x,n):
    if not n:return '—'
    p=x/n; z=stats.norm.ppf(.975); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    m=(p+z*z/(2*n))/(1+z*z/n)
    return ci(100*p,100*(m-h),100*(m+h),2)
def blocksums(a,g,mask):
    a=np.asarray(a,float)
    sums=np.zeros((max(g)+1,)+a.shape[1:])
    np.add.at(sums,g[mask],a[mask])
    return sums
def edges(k,g):
    # Physical transition indices retain discarded refreshes. Require the whole span to stay in the block.
    z=ix[k:]; yes=(trans[z]-trans[z-k]==k)
    for j in range(1,k+1):yes &= g[z]==g[z-j]
    return z[yes]
def exactdots(x,g,mask):
    # E(row_i dot row_j) over two DISTINCT pages drawn without replacement.
    n=np.bincount(g[mask],minlength=max(g)+1)
    den=np.maximum(1,n*(n-1))
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=x[:,None]
    total=blocksums(x,g,mask)
    squares=blocksums(np.einsum('ij,ij->i',x,x),g,mask)
    return (np.einsum('ij,ij->i',total,total)-squares)/den
def rowdot(x,z,j):return np.einsum('ij,ij->i',x[z],x[j],dtype='float64')
def lag_audit():
    para('## 1. Which shop features persist across refreshes?')
    para('Every lag counts original transition positions. Both endpoints must pass the cohort filter. Within-round comparisons require the entire intervening span to stay at that level and round. The exact null is the mean over all order permutations of eligible pages in the indicated block. Same/cross are equal-ID probabilities per identified aligned/unaligned slot comparison, expressed in percentage points. Multiset overlap counts shared copies per page pair. Bond overlap counts distinct shared bonds, including multi-bond cards. Tier entries are centered product correlations pooled by within-block variance, corrected for the negative finite-block permutation mean. Item ID and tier use percentage points. A block with no variation gives no information about its tier correlation. Windows at lags 6–10 and 11–15 pool all corresponding pairs.')
    para('Intervals and p values in this section use uploader-clustered influence scores conditional on observed block margins. Cluster count, raw rate and exact order-null rate for the headline contrasts appear below. Time and flagged-event slices hold observed time/flags fixed. Outcome-derived flag slices are descriptive.')
    result={}; diag=[]; era_lag={}
    coh={'ALL_PAID':paid,'STRICT_CLEAN':strict,'STRICT_720P':strict&(height==720),
         'ITEM_CONF90':paid&(col('item_conf')>=.9),'PAID_720P':paid&(height==720),
         'ALL_EVENTS':np.ones(N,bool),'PRE':paid&~E,'POST':paid&E}
    for name,base in coh.items():
      for gn,g in [('VL',G),('VLR',H)]:
        short=name not in ('ALL_PAID','STRICT_CLEAN','STRICT_720P')
        shapes=[('ID overlap','overlap',OC,base),('same slot','same',None,base),('cross slot','cross',None,base)]
        shapes += [(key,'corr',f,base&tier_ok&(TC.sum(1)==K)) for key,f in [('mean tier',T.sum(1)/K),('T5+6',TC[:,4:].sum(1)),('T1+2',TC[:,:2].sum(1)),('max=L',(T.max(1)==L).astype(float))]]
        shapes += [(k,'dot',(BC[:,[b in core if k=='core' else b not in core for b in bonds]]>0).astype(np.int8),base&bond_ok) for k in ('core','addon')]
        shapes += [('item ID','cat',I,base&(I>=0)),('item tier','cat',IT,base&(IT>0))]
        for key,mode,x,mask in shapes:
          if name in ('ITEM_CONF90','PAID_720P','ALL_EVENTS') and mode!='cat':continue
          if name in ('PRE','POST') and key not in ('ID overlap','cross slot','item ID'):continue
          ed=[edges(k,g) for k in range(1,16 if not short else 3)]
          n=np.bincount(g[mask],minlength=max(g)+1)
          scale=100 if mode in ('same','cross','cat') else 1
          den0=np.ones(len(n)); denom=np.ones(N)
          if mode in ('same','cross'):
            sumid=exactdots(OC,g,mask); sumknown=exactdots((S>=0).sum(1),g,mask)
            sameid=np.zeros(len(n)); sameknown=np.zeros(len(n))
            for j in range(5):
                good=mask&(S[:,j]>=0)
                counts=np.bincount(g[good]*len(od)+S[good,j],minlength=len(n)*len(od)).reshape(len(n),-1)
                sameid+=(counts*(counts-1)).sum(1)/np.maximum(1,n*(n-1))
                valid=counts.sum(1)
                sameknown+=valid*(valid-1)/np.maximum(1,n*(n-1))
            exp,den0=(sameid,sameknown) if mode=='same' else (sumid-sameid,sumknown-sameknown)
          elif mode=='corr':
            av=blocksums(x,g,mask)/np.maximum(n,1); x=x-av[g]
            den0=blocksums(x*x,g,mask)/np.maximum(n,1); exp=-den0/np.maximum(1,n-1)
          elif mode=='cat':
            size=int(x.max()+1); ns=np.bincount(g[mask]*size+x[mask],minlength=len(n)*size).reshape(len(n),size)
            exp=(ns*(ns-1)).sum(1)/np.maximum(1,n*(n-1))
          elif mode=='overlap':
            exp=sum(exactdots((x>=j).astype(np.int8),g,mask) for j in range(1,1+int(x.max())))
          else:exp=exactdots(x,g,mask)
          chunks=defaultdict(list)
          for k,z in enumerate(ed,1):
            z=z[mask[z]&mask[z-k]]; j=z-k
            if mode in ('same','cross'):
                eq=(S[z]==S[j])&(S[z]>=0); same=eq.sum(1); valid=((S[z]>=0)&(S[j]>=0)).sum(1)
                a,b=(same,valid) if mode=='same' else (rowdot(OC,z,j)-same,(S[z]>=0).sum(1)*(S[j]>=0).sum(1)-valid)
            elif mode=='corr':a=x[z]*x[j]; b=den0[g[z]]
            elif mode=='cat':a=x[z]==x[j]; b=np.ones(len(z))
            elif mode=='overlap':a=np.minimum(x[z],x[j]).sum(1); b=np.ones(len(z))
            else:a=rowdot(x,z,j); b=np.ones(len(z))
            data=np.column_stack([z,a,b,exp[g[z]],den0[g[z]]])
            label=str(k) if k<=5 else ('6–10' if k<=10 else '11–15')
            chunks[label].append(data)
            if k==1:
                sr=R[z]==R[j]
                for cut,m in [('dt<1.2',sr&(dt[z]<1.2)),('1.2–2.5',sr&(dt[z]>=1.2)&(dt[z]<2.5)),('2.5–5',sr&(dt[z]>=2.5)&(dt[z]<5)),('5–12',sr&(dt[z]>=5)&(dt[z]<12)),('12+',sr&(dt[z]>=12)),('cross round',~sr),('dt<2',sr&(dt[z]<2)),('dt≥2',sr&(dt[z]>=2)),('chess freeze',col('frozen_carryover')[z]|(col('num_frozen_slots')[z]>0)),('item mutation',col('is_item_only_mutate')[z])]:
                    if (gn=='VL' or cut!='cross round') and (not short or mode=='cat'):chunks[cut].append(data[m])
          for label,ls in chunks.items():
            v=np.vstack(ls); z=v[:,0].astype(int); u=U[z]
            est=contrast(v[:,1],v[:,2],v[:,3],v[:,4],u,scale)
            observed=v[:,1].sum()/v[:,2].sum()*scale if v[:,2].sum() else np.nan
            null=v[:,3].sum()/v[:,4].sum()*scale if v[:,4].sum() else np.nan
            result[name,gn,label,key]=(len(z),observed,null,*est)
            if name in ('PRE','POST') and gn=='VLR' and label=='1':
                _,f,m=ratio_parts(v[:,1],v[:,2],u)
                _,ff,mm=ratio_parts(v[:,3],v[:,4],u)
                era_lag[name,key]=(est[0],scale*(f-ff),m|mm)
            if (label in ('1','2') and key in ('ID overlap','same slot','cross slot','item ID') or name in ('ITEM_CONF90','PAID_720P','ALL_EVENTS') and label in ('dt<2','dt≥2','chess freeze','item mutation')) and (name!='ALL_EVENTS' or label in ('chess freeze','item mutation')):
                diag.append([name,gn,label,key,len(z),len(set(u)),f'{observed:.4f}',f'{null:.4f}',ci(*est[:3],4),pstr(est[3])])
    global lag_results
    lag_results=result
    for key in ('ID overlap','cross slot','item ID'):
        x,f,m=era_lag['POST',key]; y,g,n=era_lag['PRE',key]
        findings['era',key]=interval(x-y,f-g,m|n)
    klist=['ID overlap','same slot','cross slot','mean tier','T5+6','T1+2','max=L','core','addon','item ID','item tier']
    for name in ('ALL_PAID','STRICT_CLEAN','STRICT_720P'):
      for gn in ('VL','VLR'):
        rows=[]
        for lag in ['1','2','3','4','5','6–10','11–15','dt<1.2','1.2–2.5','2.5–5','5–12','12+','cross round']:
            if (name,gn,lag,klist[0]) not in result:continue
            vals=[]
            for key in klist:
                n,_,_,x,lo,hi,p=result[name,gn,lag,key]
                vals.append(ci(x,lo,hi,3) if n else '—')
            rows.append([lag,*vals])
        table(name+' · '+gn,['Lag or lag-1 time',*klist],rows)
    table('Observed and permutation-expected rates, including equipment controls',['Cohort','Block','Lag/slice','Metric','Pairs','Uploaders','Observed','Null','Excess [95%]','p'],diag)
    for name in ('ALL_PAID','STRICT_CLEAN','STRICT_720P'):
        for key in ('cross slot','item ID'):findings[name+' '+key]=result[name,'VLR','1',key]

def cond_table(src,out,allowed,anchors,h,block,shuf):
    # Fixed design, same two information pages at every horizon.
    valid=allowed[anchors]
    bins=np.minimum(2,src[shuf[anchors-1]]+src[shuf[anchors]])[valid]
    hits=out[shuf[anchors+1+h]][valid]
    return np.bincount(bins,weights=hits,minlength=3),np.bincount(bins,minlength=3)
def auc_stats(y,p,u):
    order=np.argsort(p,kind='stable'); y=y[order]; u=u[order]; p=p[order]
    _,f,g=np.unique(p,return_index=True,return_inverse=True)
    pos=np.add.reduceat(y,f); neg=np.add.reduceat(1-y,f); P=pos.sum(); Q=neg.sum()
    if not P or not Q:return np.nan,np.zeros(UCOUNT)
    v=(np.cumsum(neg)-neg/2)/Q; w=(P-np.cumsum(pos)+pos/2)/P
    auc=pos@v/P
    return auc,clusters(y*(v[g]-auc)/P+(1-y)*(w[g]-auc)/Q,u)
def fit_logit(x,y,off,train,test):
    # Ridge penalty in total Bernoulli log-likelihood units; fixed for all folds.
    xt=np.ascontiguousarray(x[train]); yt=y[train]; ot=off[train]
    def objective(w):
        s=ot+xt@w
        return np.logaddexp(0,s).sum()-yt@s+2*(w@w),xt.T@(special.expit(s)-yt)+4*w
    fit=optimize.minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-10})
    if not fit.success:raise RuntimeError(fit.message)
    return special.expit(off[test]+x[test]@fit.x)
def pred_audit():
    para('## 2. Forecasts available after seeing two pages')
    para('An anchor is the second history page. The outcome is one, two or three original refreshes later. Every intervening page must be ZM, unfrozen, high confidence (minimum ≥0.85), without single-slot mutation, at the same level and round. The cutoff applies to every internal time gap. No intermediate outcome or future wait is a predictor. Retrospective cohort membership can itself depend on video-level annotations. Slots refer to chess positions. Candidate operators are all visible built-ins eligible by level and patch, including identities potentially banned in that match. A row is a uniformly weighted candidate × forecast opportunity. Seeing an identity twice includes two copies on one page. Named-target samples and tier-specific results follow the pooled table.')
    para('Operator, item ID and item tier outcomes mean appearance on a page. For chess tiers, high tiers and bonds, outcome is the fraction of chess slots bearing the target. The table also gives expected count per page. For density rows log loss, Brier and AUC predict the label of a uniformly chosen slot. An item forecast requires recognized item history and outcome. Relative gains use B0 minus M1 for loss and Brier, M1 minus B0 for AUC. Larger values favor M1.')
    para('Five deterministic GroupKFold folds hold out entire uploaders. Both B0s begin with a fold-trained, smoothed level × round prior. Online B0 adds same-level ZM observations strictly before the two inputs with 12 pseudo-pages. The Bayesian update column adds the two observed pages to this same posterior. The retrospective B0 uses the other same-level pages in the entire match, excluding both history pages and the full forecast window, and an inferred ban indicator. Its future information makes it a diagnostic. M1 also uses capped past counts, source-slot persistence, same- vs cross-position recurrence, recent tier and bond composition, high-tier load and elapsed time already known at the second page. Logistic calibration and all coefficients are fitted inside training folds. Grouped intervals condition on these fitted predictions.')
    para('Order-null rates come from 499 seeded joint page permutations within video × level × round, preserving eligibility and entire page contents. Raw minus order-null is a within-block timing association. Order-null differences between exposure bins include static pool information and target/level mix. Online posterior changes are model-dependent and causal in feature timing. Neither quantity identifies a hidden server transition law. Randomization p values are two-sided equal-tail ranks with add-one correction. Scores and intervals are per candidate, including negatives.')
    known=zm&~col('frozen_carryover')&(col('num_frozen_slots')==0)&~col('is_single_slot_mutate')&(col('min_slot_conf')>=.85)
    built=sorted({o for cat in catalog for o,j in cat['chess'].items() if j.get('visible') and not j['isGolden'] and not j['isDiy']})
    opcounts=np.column_stack([OC[:,od[o]] if o in od else np.zeros(N,int) for o in built]).astype(np.uint8)
    op_t=np.array([next(j['tier'] for cat in catalog if (j:=cat['chess'].get(o))) for o in built])
    item_t=np.array([next((j['tier'] for cat in catalog if (j:=cat['items'].get(o))),99) for o in itemids])
    desc=[('operator',built,opcounts,(opcounts>0)*1.,op_t),('high T5+6',['T5+6'],TC[:,4:].sum(1)[:,None],TC[:,4:].sum(1)[:,None]/K[:,None],np.array([5])),
          ('chess tier',[f'T{i}' for i in range(1,7)],TC,TC/K[:,None],np.arange(1,7))]
    for name,choose in [('core bond',[i for i,b in enumerate(bonds) if b in core]),('addon bond',[i for i,b in enumerate(bonds) if b not in core])]:
        desc.append((name,[bonds[i] for i in choose],BC[:,choose],BC[:,choose]/K[:,None],np.ones(len(choose))))
    desc += [('item ID',itemids,(I[:,None]==np.arange(len(itemids))).astype(int),(I[:,None]==np.arange(len(itemids)))*1.,item_t),
             ('item tier',[f'T{i}' for i in range(1,7)],(IT[:,None]==np.arange(1,7)).astype(int),(IT[:,None]==np.arange(1,7))*1.,np.arange(1,7))]
    rows=[];scores=[];detail=[]; seenfold=[]; mixrows=[]
    for name,labels,src,y,tiers in desc:
      src=np.ascontiguousarray(src,dtype=np.int8); y=np.ascontiguousarray(y)
      m=known.copy()
      if name.startswith('item'):m &= I>=0
      allowed=(L[:,None]>=tiers)
      forbidden=np.zeros_like(allowed)
      for e in range(2):
        if name=='operator':
            allowed[E==e] &= np.array([o in catalog[e]['chess'] and catalog[e]['chess'][o].get('visible',False) for o in labels])
            for g,idx in r[E==e].groupby('inferred_banned_core_bonds').groups.items():
                ban=set(g.split('|')); forbidden[idx]=np.array([bool(bs:=bondlist(o,e)&core) and bs<=ban for o in labels])
        if name=='item ID':
            allowed[E==e] &= np.array([o in catalog[e]['items'] and not catalog[e]['items'][o]['isGolden'] and not catalog[e]['items'][o]['shopExcluded'] and not catalog[e]['items'][o]['hideInShop'] and o not in ('chess_item_5_07_e_a','chess_item_6_11_e_a') for o in labels])
      origin=zm.copy()
      if name.startswith('item'):origin &= I>=0
      past=np.zeros_like(y); npast=np.zeros(N); allsum=blocksums(y,G,origin); alln=np.bincount(G[origin],minlength=G.max()+1)
      for g,ixs in r.groupby(G).indices.items():
        good=origin[ixs]; past[ixs]=np.cumsum(y[ixs]*good[:,None],axis=0)-y[ixs]*good[:,None]; npast[ixs]=np.cumsum(good)-good
      for cut in (1.5,0.):
       for h in (0,1,2) if name=='operator' else (0,1):
        target=edges(2+h,H); valid=np.ones(len(target),bool)
        for i in range(3+h):
            valid &= m[target-i]
            if i<2+h:valid &= dt[target-i]>=cut
        anch=target[valid]-1-h
        anch=anch[allowed[anch].any(1)]
        if not len(anch):continue
        t=anch+1+h; old=anch-1
        ar,j=np.where(allowed[anch]); a=anch[ar]; dst=t[ar]; prior=old[ar]; u=U[a]
        yv=y[dst,j]
        f1=src[a,j]; f2=src[prior,j]; bins=np.minimum(2,f1+f2)
        overlap=np.zeros(len(a)); slotmean=np.zeros(len(a)); assoc_t=np.zeros(len(a)); assoc_b=np.zeros(len(a))
        if name=='operator':
            ids=np.array([od.get(o,-2) for o in labels])[j]
            sm=S[a]==ids[:,None]; sm2=S[prior]==ids[:,None]
            overlap=(sm&sm2).sum(1); slotmean=(sm+sm2)@np.arange(5)/4.
            tt=tiers[j]-1; assoc_t=TC[a,tt]+TC[prior,tt]
            for e in range(2):
                sel=(E[a]==e)&(ids>=0)
                assoc_b[sel]=((BC[a[sel]]+BC[prior[sel]])*maps[e][ids[sel]]).sum(1)
        baseline_matrix=np.column_stack([np.ones(len(a)),(L[a]-4)/2,(R[a]-8)/4])
        extra=np.column_stack([np.minimum(3,f1),np.minimum(3,f2),f1*f2,overlap,slotmean,assoc_t/5,assoc_b/5,
                               (TC[a,4:].sum(1)+TC[prior,4:].sum(1))/5,np.log1p(np.minimum(dt[a],60))/3,
                               (f1+f2)*np.log1p(np.minimum(dt[a],60))/3])
        post={k:np.empty(len(a)) for k in ('online','retrospective','online M1','retrospective M1','updated')}
        foldcount=[]; population=np.zeros_like(y[anch])
        for train,test in GroupKFold(5).split(anch,groups=U[anch]):
            test_u=np.unique(U[anch[test]]); iste=np.isin(u,test_u); istr=~iste
            allowed_train=origin&~np.isin(U,test_u)
            lev=blocksums(y,L,allowed_train); ln=np.bincount(L[allowed_train],minlength=7)
            lr=L*17+R; cell=blocksums(y,lr,allowed_train); cn=np.bincount(lr[allowed_train],minlength=max(lr)+1)
            pop=(cell[lr[a],j]+20*(lev[L[a],j]+.5)/(ln[L[a]]+1))/(cn[lr[a]]+20)
            population[ar[iste],j[iste]]=pop[iste]
            pre=past[prior,j]; n=npast[prior]
            pp=(pre+12*pop)/(n+12)
            post['updated'][iste]=((pre+12*pop+y[a,j]+y[prior,j])/(n+14))[iste]
            excluded=sum(y[prior+k,j]*origin[prior+k] for k in range(3+h))
            nexc=sum(origin[prior+k].astype(int) for k in range(3+h))
            pr=(allsum[G[a],j]-excluded+12*pop)/(alln[G[a]]-nexc+12)
            for key,pt in [('online',pp),('retrospective',pr)]:
                offset=special.logit(np.clip(pt,1e-6,1-1e-6))
                x=np.column_stack([baseline_matrix,offset/5]+([forbidden[a,j]] if key=='retrospective' else []))
                post[key][iste]=fit_logit(x,yv,offset,istr,iste)
                post[key+' M1'][iste]=fit_logit(np.column_stack([x,extra]),yv,offset,istr,iste)
            foldcount.append(str(len(test_u)))
        if cut==1.5 and h==0:seenfold.append([name,len(anch),len(set(V[anch])),len(set(u)),' / '.join(foldcount)])
        for mode in ('online','retrospective'):
            p0=np.clip(post[mode],1e-9,1-1e-9); p1=np.clip(post[mode+' M1'],1e-9,1-1e-9)
            def ll(p):return -yv*np.log(p)-(1-yv)*np.log1p(-p)
            def br(p):return p*p-2*p*yv+yv
            d1=estimate(ll(p0)-ll(p1),np.ones(len(a)),u)
            d2=estimate(br(p0)-br(p1),np.ones(len(a)),u)
            a0,i0=auc_stats(yv,p0,u); a1,i1=auc_stats(yv,p1,u)
            ad=interval(a1-a0,i1-i0,np.bincount(u,minlength=UCOUNT)>0)
            scores.append([cut,name,h,mode,len(anch),f'{ll(p0).mean():.6f}',ci(*d1[:3],6),f'{br(p0).mean():.6f}',ci(*d2[:3],6),f'{a0:.4f}',f'{a1:.4f}',ci(*ad[:3],5)])
            if name=='operator' and h==0 and cut==1.5 and mode=='online':findings['score']=d1
        # Only valid/recognizable pages are exchanged. Sorting by H keeps permutation blocks disjoint.
        permset=np.flatnonzero(m); order=np.argsort(H[permset],kind='stable'); grp=H[permset][order]; positions=permset[order]
        rng=np.random.default_rng(310012+h); draws=[]; identity=ix.copy()
        def shuffle():
            identity[positions]=positions[np.lexsort((rng.random(len(positions)),grp))]
            return identity
        for _ in range(499):
            num,den=cond_table(src,y,allowed,anch,h,H,shuffle())
            draws.append(np.divide(num,den,out=np.full(3,np.nan),where=den>0))
        draws=np.array(draws)
        # Exact conditional randomization distribution of the outcome given history pages drawn
        # without replacement within a block, evaluated as a ratio of expected totals.
        # Enumerate ordered source pairs by grouping counts for each target; destination is
        # uniformly distributed among the remaining pages. Numerical expectation has no MC error.
        nullnum=np.zeros((len(anch),3)); nullden=nullnum.copy(); mixnum=nullnum.copy()
        for block,idxa in pd.Series(np.arange(len(anch))).groupby(H[anch]).groups.items():
            z=permset[H[permset]==block]; n=len(z)
            if n<3:continue
            js=allowed[z[0]]; count=np.minimum(src[z][:,js],2); yy=y[z][:,js]; total=yy.sum(0)
            nums=np.zeros(3); dens=np.zeros(3)
            for c1 in range(3):
              m1=count==c1; n1=m1.sum(0); s1=(m1*yy).sum(0)
              for c2 in range(3):
                m2=count==c2; n2=m2.sum(0); s2=(m2*yy).sum(0); same=int(c1==c2)
                pairs=n1*(n2-same); rem=pairs*total-s1*(n2-same)-s2*(n1-same)
                cell=min(2,c1+c2); dens[cell]+=pairs.sum()/(n*(n-1)); nums[cell]+=rem.sum()/(n*(n-1)*(n-2))
                mixnum[idxa,cell]+=(population[np.asarray(idxa)][:,js]@pairs)/(n*(n-1))
            nullnum[idxa]=nums; nullden[idxa]=dens
        for cell in range(3):
            sel=bins==cell; obs=estimate(yv[sel],np.ones(sel.sum()),u[sel],100)
            nn=nullnum[:,cell]; nd=nullden[:,cell]
            on=clusters(yv[sel],u[sel]); de=clusters(np.ones(sel.sum()),u[sel])
            en=clusters(nn,U[anch]); ed=clusters(nd,U[anch])
            shift=contrast(on,de,en,ed,np.arange(UCOUNT),100)
            exp=en.sum()/ed.sum() if ed.sum() else np.nan
            q=draws[:,cell]; q=q[np.isfinite(q)]
            pv=min(1,2*(1+min((q<=obs[0]/100+1e-12).sum(),(q>=obs[0]/100-1e-12).sum()))/(len(q)+1)) if len(q) and np.isfinite(obs[0]) else np.nan
            mean=lambda x: np.mean(x[sel]) if sel.any() else np.nan
            den_slot=name in ('high T5+6','chess tier','core bond','addon bond')
            # Uncalibrated same empirical-Bayes model before/after two-page update.
            delta=(y[a,j]+y[prior,j]-2*post['updated'])/(npast[prior]+12)
            up=estimate(delta[sel],np.ones(sel.sum()),u[sel],100)
            row=[cut,name,h,('0','1','2+')[cell],int(sel.sum()),ci(*obs[:3],3),f'{100*exp:.3f}',ci(*shift[:3],3),pstr(pv),ci(*up[:3],3),f'{100*mean(post["online M1"]):.3f}',f'{mean(yv*K[dst]) if den_slot else mean(yv):.4f}']
            rows.append(row)
            if name=='operator' and cut==1.5:
                mix=estimate(nn-mixnum[:,cell],nd,U[anch],100)
                mixrows.append([h,('0','1','2+')[cell],f'{100*mixnum[:,cell].sum()/ed.sum():.3f}',f'{100*exp:.3f}',ci(*mix[:3],3),ci(*shift[:3],3)])
            if name=='operator' and cut==1.5:findings['forecast',h,cell]=(sel.sum(),*obs[:3],*shift[:3],pv)
        if cut==1.5 and (name in ('chess tier','core bond','addon bond','item tier') or name in ('operator','item ID')):
            # Named examples are fixed IDs, independent of outcomes.
            names=list(range(len(labels))) if 'bond' in name or 'tier' in name else [i for i,o in enumerate(labels) if o in ('chess_char_1_12_a','chess_char_5_11_a','chess_char_6_02_a','chess_item_1_04_e_a','chess_item_5_05_e_a')]
            for jj in names:
                rr=[]
                for cell in range(3):
                    sel=(j==jj)&(bins==cell)
                    value=estimate(yv[sel],np.ones(sel.sum()),u[sel],100)
                    rr.append(str(sel.sum())+' · '+ci(*value[:3],2))
                detail.append([name,labels[jj],h,*rr])
    table('Eligible forward sequences at the primary cutoff',['Target','Anchors','Videos','Uploaders','Held-out uploaders by fold'],seenfold)
    table('Previous two pages → next three horizons',['Min gap s','Target','h (t+h)','Prior count','Opportunities','Observed % [95%]','Order-null %','Timing Δ pp [95%]','Perm p','Bayes update pp [95%]','OOF M1 %','E[count]'],rows)
    table('Cross-validated forecast scores',['Min gap','Target','h','B0','Anchors','B0 LL','LL gain [95%]','B0 Brier','Brier gain [95%]','B0 AUC','M1 AUC','AUC gain [95%]'],scores)
    table('Operator decomposition · candidate, level and round mix held at its order-null exposures',['h','Prior count','Fold population %','Within-block null %','Block minus population pp [95%]','Observed minus block pp [95%]'],mixrows)
    para('The block-minus-population contrast evaluates the same identity, level and round mix using a fold-trained population rate. It includes uncertain bans, remaining stock, round-local composition, uploader differences, finite-block conditioning and population-model error. No observational split here separately identifies the causal contribution of depletion.')
    table('Named targets, primary gap · opportunities and observed % [95%]',['Target family','Target','h','0','1','2+'],detail)

if __name__=='__main__':
    # Make the shared analysis state available to the companion without re-reading Parquet.
    sys.modules['astra_mega_cardwave']=sys.modules[__name__]
    print('Computing exact lag centers',flush=True)
    lag_audit()
    print('Calculating held-out forecasts and order randomizations',flush=True)
    pred_audit()
    print('Evaluating pool laws and distinct pairs',flush=True)
    from astra_mega_verify import verify
    verify()
    report=ROOT/'astra_mega_cardwave_report.md'
    opening=['# Season 3 shop audit · 牌浪、牌包与前两刷预测','']
    for line in headline:opening.extend([line,''])
    report.write_text('\n'.join(opening+OUT)+'\n',encoding='utf-8')
    print(report,report.stat().st_size,flush=True)



