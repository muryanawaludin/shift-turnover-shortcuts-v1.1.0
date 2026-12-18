import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pandas as pd, numpy as np, os, time
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
RC=['overall_rating','work_life_balance','culture_values','career_opp','comp_benefits','senior_mgmt']
CAT=['recommend','ceo_approv','outlook']
def load(): return pd.read_pickle(WORK+'/work.pkl')
def ratings_X(d):
    X=d[RC].astype(float).copy()
    for c in RC[1:]: X['miss_'+c]=X[c].isna().astype(int)
    for c in CAT:
        for v in ['v','o','r','x']: X[f'{c}_{v}']=(d[c]==v).astype(int)
    return X
def ece(y,p,b=15):
    bins=np.minimum((p*b).astype(int),b-1); e=0.
    for k in range(b):
        m=bins==k
        if m.any(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
    return e
def metrics(y,p): return dict(pr_auc=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),ece=ece(y,p),base=y.mean())
def save(rows,name):
    f=f'{WORK}/res/{name}.csv'; pd.DataFrame(rows).to_csv(f,index=False); return f
def runs(d,seeds=range(5),k=5):
    for s in seeds:
        for f in range(k):
            te=(d[f'fold{s}']==f).values; yield s,f,~te,te
