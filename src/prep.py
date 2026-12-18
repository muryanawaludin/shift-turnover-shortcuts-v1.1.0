import pandas as pd, numpy as np, time, sys
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from neutral import neutralise, probe_features, flip_tense
from folds import make_folds
N=200_000
d=pd.read_pickle(WORK+'/clean.pkl').drop(columns=['diversity_inclusion','period'])
d=d.sample(N,random_state=0).reset_index(drop=True)
for c in ['headline','pros','cons']: d[c]=d[c].fillna('').astype(str)
t=time.time()
for c in ['pros','cons','headline']:
    d[c+'_n']=d[c].map(neutralise)
    d[c+'_f']=d[c].map(flip_tense)
print('neutralise s',round(time.time()-t),flush=True)
P=np.array([probe_features(h+' . '+p+' . '+c) for h,p,c in zip(d.headline,d.pros,d.cons)])
d['pb_past'],d['pb_lex'],d['pb_len']=P[:,0],P[:,1],P[:,2]
# folds: 5 seeds x 5 firm-grouped folds (greedy balanced assignment, see folds.py)
for s in range(5): d[f'fold{s}']=make_folds(d.firm,5,s)
d.to_pickle(WORK+'/work.pkl')
print(d.shape, d.former.mean().round(3), d.firm.nunique(), d.year.value_counts().sort_index().to_dict())
print(d.groupby('former')[['pb_past','pb_lex']].mean().round(3))
print(d.groupby('fold0').agg(n=('former','size'),pos=('former','mean'),firms=('firm','nunique')).round(3))
