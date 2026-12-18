"""Placebo for SHIFT (text-only theme features, fixed k=10, tau=0.05): neutralisation cost on the main task (former status, all reviews)
vs the placebo task (overall_rating>=4 within current employees). Seed 0 folds; hierarchy fitted on training rows only."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from shift import *
d=load(); yf=d.former.values; yr=(d.overall_rating>=4).astype(int).values; cur=yf==0
rows=[]
for s,f,tr,te in runs(d,seeds=[0]):
    for cond,sfx in [('orig',''),('neut','_n')]:
        E={seg:np.load(f'{WORK}/emb/{seg}{sfx}.npy').astype(np.float32) for seg in ['pros','cons']}
        Z=np.hstack([soft(E[seg],Tree(E[seg][tr],s).level(10)[0],0.05) for seg in E])
        for task,y,g in [('main: former status',yf,np.ones(len(d),bool)),('placebo: rating>=4 (current)',yr,cur)]:
            a,b=tr&g,te&g; p=gbm(s,400,2).fit(Z[a],y[a]).predict_proba(Z[b])[:,1]
            rows.append(dict(task=task,cond=cond,seed=s,fold=f,**metrics(y[b],p)))
    pd.DataFrame(rows).to_csv(WORK+'/res/placebo_shift.csv',index=False); print(f,[(r['task'][:4],r['cond'],round(r['pr_auc'],3)) for r in rows[-4:]],flush=True)
