import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
d=load(); y=d.former.values; X=ratings_X(d); PB=d[['pb_past','pb_lex','pb_len']].values
rows=[]
def gbm(seed): return lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=seed,n_jobs=4)
for s,f,tr,te in runs(d):
    t=time.time()
    rows.append(dict(model='B0 majority',seed=s,fold=f,**metrics(y[te],np.full(te.sum(),y[tr].mean()))))
    lr=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=2000))
    lr.fit(X[tr],y[tr]); rows.append(dict(model='B1 LR ratings',seed=s,fold=f,**metrics(y[te],lr.predict_proba(X[te])[:,1])))
    m=gbm(s); m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; rows.append(dict(model='B2 LGBM ratings',seed=s,fold=f,**metrics(y[te],p)))
    np.save(f'{WORK}/pred/B2_{s}_{f}.npy',p)
    m=gbm(s); m.fit(PB[tr],y[tr]); rows.append(dict(model='B8 shortcut probe',seed=s,fold=f,**metrics(y[te],m.predict_proba(PB[te])[:,1])))
    print(s,f,round(time.time()-t),round(rows[-2]['pr_auc'],3),round(rows[-1]['pr_auc'],3),flush=True)
save(rows,'base_tab')
