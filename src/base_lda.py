"""B4: LDA (10 topics for pros, 10 for cons) + ratings. usage: base_lda.py COND  (orig | neut)"""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import lightgbm as lgb
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
cond=sys.argv[1] if len(sys.argv)>1 else 'orig'; sfx='_n' if cond=='neut' else ''
d=load(); y=d.former.values; X=ratings_X(d).values
K=10; rows=[]
import glob
for s,f,tr,te in runs(d):
    t=time.time(); feats=[]
    rng=np.random.RandomState(s); sub=rng.choice(np.where(tr)[0],min(60000,tr.sum()),replace=False)
    for c in ['pros','cons']:
        cv=CountVectorizer(min_df=10,max_features=20000,stop_words='english'); A=cv.fit_transform(d[c+sfx].iloc[sub])
        lda=LatentDirichletAllocation(K,learning_method='online',batch_size=2048,max_iter=10,random_state=s,n_jobs=1).fit(A)
        feats.append(lda.transform(cv.transform(d[c+sfx])))
    Z=np.hstack([X]+feats)
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=s,n_jobs=2)
    m.fit(Z[tr],y[tr]); p=m.predict_proba(Z[te])[:,1]; np.save(f'{WORK}/pred/B4{cond}_{s}_{f}.npy',p)
    rows.append(dict(model=f'B4 LDA(10+10) + ratings ({cond})',seed=s,fold=f,**metrics(y[te],p)))
    print(s,f,round(time.time()-t),round(rows[-1]['pr_auc'],3),flush=True); save(rows,f'base_lda_{cond}')
