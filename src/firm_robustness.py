"""Firm-level robustness from stored out-of-fold predictions: pooled vs firm-weighted (1/n_firm) PR-AUC, firms >=100 reviews only, macro per-firm ROC-AUC."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pickle
from common import *
d=load(); y=d.former.values; firm=d.firm.values
rows=[]
for s in range(5):
    for f in range(5):
        te=np.where(d[f'fold{s}']==f)[0]; P={}
        for k,nm in [('B2','B2 ratings only'),('B3orig','B3 TF-IDF (orig)'),('B3neut','B3 TF-IDF (neut)')]: P[nm]=np.load(f'{WORK}/pred/{k}_{s}_{f}.npy')
        for cond in ['neut','orig']:
            r=pickle.load(open(f'{WORK}/res/shift_{cond}_{s}_{f}.pkl','rb')); assert (r['te']==te).all()
            P[f'SHIFT k* ({cond})']=r['preds']['SHIFT (k*)']; P[f'SHIFT k=10 ({cond})']=r['preds']['SHIFT k=10']
            if cond=='neut': P['B6 SBERT + ratings']=r['preds']['B6 SBERT mean + ratings']
        yt=y[te]; ft=firm[te]; cnt=pd.Series(ft).map(pd.Series(ft).value_counts()).values; w=1/cnt; big=cnt>=100
        for nm,p in P.items():
            fr=[]
            for u in np.unique(ft[big]):
                m=ft==u
                if 0<yt[m].mean()<1: fr.append(roc_auc_score(yt[m],p[m]))
            rows.append(dict(model=nm,seed=s,fold=f,pr_pooled=average_precision_score(yt,p),pr_firmw=average_precision_score(yt,p,sample_weight=w),
                pr_big=average_precision_score(yt[big],p[big]),roc_pooled=roc_auc_score(yt,p),roc_firmw=roc_auc_score(yt,p,sample_weight=w),roc_macro_firm=np.mean(fr),n_firms_big=len(fr)))
    print(s,flush=True)
R=pd.DataFrame(rows); R.to_csv(WORK+'/res/firm_robustness.csv',index=False)
print(R.groupby('model')[['pr_pooled','pr_firmw','pr_big','roc_pooled','roc_firmw','roc_macro_firm','n_firms_big']].mean().round(3).sort_values('pr_pooled').to_string())
