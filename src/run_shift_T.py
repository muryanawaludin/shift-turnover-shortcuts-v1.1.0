"""SHIFT + ablations + B6 over firm-grouped folds. usage: run_shift.py COND SEED [FOLDS...]  (COND = neut | orig)"""
import os
import sys, json, pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from shift import *
from sklearn.cluster import MiniBatchKMeans
import shap
cond=sys.argv[1]; s=int(sys.argv[2]); folds=[int(x) for x in sys.argv[3:]] or range(5)
d=load(); y=d.former.values; R=ratings_X(d).values.astype(np.float32); firm=d.firm.values
sfx='_n' if cond=='neut' else ''
E={seg:np.load(f'{WORK}/emb/{seg}{sfx}.npy').astype(np.float32) for seg in ['pros','cons']}
TXT={seg:d[seg+sfx].values for seg in ['pros','cons']}
def ap(yv,p): return average_precision_score(yv,p)
for f in folds:
    out=f'{WORK}/res/shiftT_{cond}_{s}_{f}.pkl'
    if os.path.exists(out): continue
    t0=time.time(); old=(d.year<=2019).values; tf=(d[f'fold{s}']==f).values; te=tf&~old; tr=old&~tf
    rng=np.random.RandomState(100+s*10+f)
    trf=np.unique(firm[tr]); vf=set(rng.choice(trf,len(trf)//4,replace=False))
    iva=tr&np.isin(firm,list(vf)); itr=tr&~iva
    isub=np.where(itr)[0]; isub=rng.choice(isub,min(60000,len(isub)),replace=False)
    trees={seg:Tree(E[seg][tr],s) for seg in E}
    lv={seg:{k:trees[seg].level(k) for k in KS} for seg in E}
    def feats(k,tau,seg_list=('pros','cons')): return np.hstack([soft(E[seg],lv[seg][k][0],tau) for seg in seg_list])
    # tau selection (k=50) on inner split
    tau_ap={}
    for tau in TAUS:
        Z=np.hstack([R,feats(50,tau)]); m=gbm(s,200).fit(Z[isub],y[isub]); tau_ap[tau]=ap(y[iva],m.predict_proba(Z[iva])[:,1])
    tau=max(tau_ap,key=tau_ap.get)
    # k selection with 1-SE rule (SE by firm bootstrap of inner-validation AP)
    vfirm=firm[iva]; uf=np.unique(vfirm); vidx={u:np.where(vfirm==u)[0] for u in uf}
    boots=[np.concatenate([vidx[u] for u in rng.choice(uf,len(uf))]) for _ in range(200)]
    inner={}
    for k in KS:
        Z=np.hstack([R,feats(k,tau)]); p=gbm(s,200).fit(Z[isub],y[isub]).predict_proba(Z[iva])[:,1]; yv=y[iva]
        bs=[ap(yv[b],p[b]) for b in boots]; inner[k]=(ap(yv,p),np.std(bs))
    kmax=max(inner,key=lambda k:inner[k][0]); thr=inner[kmax][0]-inner[kmax][1]
    kstar=min(k for k in KS if inner[k][0]>=thr)
    # coherence-selected level (NPMI on 40k training docs, mean of pros and cons)
    tri=np.where(tr)[0]; ssub=rng.choice(len(tri),min(40000,len(tri)),replace=False)
    npmi={}; words={}
    for k in KS:
        sc=[]
        for seg in E:
            v,w=npmi_level(trees[seg].micro_tr[ssub],lv[seg][k][1],TXT[seg][tri[ssub]],lv[seg][k][1].max()+1); sc.append(v); words[(seg,k)]=w
        npmi[k]=float(np.mean(sc))
    kcoh=max(npmi,key=npmi.get)
    rows=[]; preds={}
    def fit_eval(name,Z,keep=False):
        m=gbm(s).fit(Z[tr],y[tr]); p=m.predict_proba(Z[te])[:,1]
        rows.append(dict(split='S2 temporal + new firms',model=name,cond=cond,seed=s,fold=f,**metrics(y[te],p))); preds[name]=p.astype(np.float32); return m
    models={}
    for k in KS: models[k]=fit_eval(f'SHIFT k={k}',np.hstack([R,feats(k,tau)]))
    best=f'SHIFT k={kstar}'
    rows.append({**[r for r in rows if r['model']==best][0],'model':'SHIFT (k*)'}); preds['SHIFT (k*)']=preds[best]
    rows.append({**[r for r in rows if r['model']==f'SHIFT k={kcoh}'][0],'model':'SHIFT (k_coh)'})
    if False:
        # ablation: no hierarchy (flat k-means with k* clusters directly on embeddings)
        flat=[]
        for seg in E:
            km=MiniBatchKMeans(kstar,batch_size=8192,n_init=3,random_state=s).fit(E[seg][tr]); flat.append(soft(E[seg],nrm(km.cluster_centers_),tau))
        fit_eval('SHIFT - hierarchy (flat k-means)',np.hstack([R]+flat))
        # ablation: no pros/cons split (mean embedding, one tree)
        Em=nrm(E['pros']+E['cons']); tm=Tree(Em[tr],s); Mm,_=tm.level(kstar)
        fit_eval('SHIFT - pros/cons split',np.hstack([R,soft(Em,Mm,tau)]))
        fit_eval('SHIFT text only (k*)',feats(kstar,tau))
        fit_eval('B6 SBERT mean + ratings',np.hstack([R,E['pros'],E['cons']]))
    extra=dict(tau=tau,tau_ap=tau_ap,inner=inner,kstar=kstar,kcoh=kcoh,npmi=npmi,secs=time.time()-t0)
    # SHAP + theme centroids for stability analysis (k*)
    m=models[kstar]; Zte=np.hstack([R,feats(kstar,tau)])[te]; sidx=rng.choice(len(Zte),3000,replace=False)
    sv=shap.TreeExplainer(m).shap_values(Zte[sidx]); sv=sv[1] if isinstance(sv,list) else sv
    nr=R.shape[1]; kp=lv['pros'][kstar][0].shape[0]
    extra['shap']=dict(mean_abs=np.abs(sv).mean(0),rating_block=np.abs(sv[:,:nr].sum(1)).mean(),theme_block=np.abs(sv[:,nr:].sum(1)).mean(),
        signed_mean=sv.mean(0),nr=nr,kp=kp)
    extra['centroids']={seg:lv[seg][kstar][0].astype(np.float16) for seg in E}
    extra['parents']={seg:{k:lv[seg][k][1] for k in KS} for seg in E}  # micro->theme labels at each level
    extra['micro_size']={seg:trees[seg].size for seg in E}
    if s==0: extra['words']={key:w for key,w in words.items() if key[1] in (kstar,kcoh,10,20)}
    # CPS on rows with flipped embeddings (first 20k rows of the work set)
    if s==0 and os.path.exists(f'{WORK}/emb/pros_f{"n" if cond=="neut" else ""}_000.npy'):
        idx=np.where(te[:20000])[0]
        Ef={seg:np.load(f'{WORK}/emb/{seg}_f{"n" if cond=="neut" else ""}_000.npy').astype(np.float32)[idx] for seg in E}
        Zo=np.hstack([R[idx]]+[soft(E[seg][idx],lv[seg][kstar][0],tau) for seg in E]); Zf=np.hstack([R[idx]]+[soft(Ef[seg],lv[seg][kstar][0],tau) for seg in E])
        extra['cps']=float(np.abs(m.predict_proba(Zo)[:,1]-m.predict_proba(Zf)[:,1]).mean()); extra['cps_n']=len(idx)
    pickle.dump(dict(rows=rows,preds=preds,te=np.where(te)[0],extra=extra),open(out,'wb'))
    print(cond,s,f,'k*',kstar,'kcoh',kcoh,'tau',tau,round(time.time()-t0),'s', {r['model']:round(r['pr_auc'],3) for r in rows if 'k=' not in r['model']},flush=True)
