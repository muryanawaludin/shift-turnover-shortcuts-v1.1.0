"""S2 temporal and S3 random splits for the embedding-free models (B2, B3 orig/neut, B8)."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
d=load(); y=d.former.values; X=ratings_X(d); PB=d[['pb_past','pb_lex','pb_len']].values
T={'orig':(d.headline+' . '+d.pros+' . '+d.cons).str.lower(),'neut':(d.headline_n+' . '+d.pros_n+' . '+d.cons_n)}
def gbm(): return lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=0,n_jobs=1)
splits=[]
for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(d,y)):
    a=np.zeros(len(d),bool); b=a.copy(); a[tr]=True; b[te]=True; splits.append(('S3 random',f,a,b))
old=(d.year<=2019).values; new=~old
both=d.firm.isin(set(d.firm[old])&set(d.firm[new])).values
splits.append(('S2 temporal, same firms',0,old&both,new&both))
for f in range(5):
    tf=(d.fold0==f).values; splits.append(('S2 temporal + new firms',f,old&~tf,new&tf))
rows=[]
for sp,f,tr,te in splits:
    t=time.time()
    m=gbm().fit(X[tr],y[tr]); rows.append(dict(split=sp,model='B2 LGBM ratings',fold=f,**metrics(y[te],m.predict_proba(X[te])[:,1])))
    m=gbm().fit(PB[tr],y[tr]); rows.append(dict(split=sp,model='B8 shortcut probe',fold=f,**metrics(y[te],m.predict_proba(PB[te])[:,1])))
    for cond,tx in T.items():
        v=TfidfVectorizer(min_df=5,max_features=100000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
        A=v.fit_transform(tx[tr]); lr=LogisticRegression(max_iter=1000,solver='liblinear').fit(A,y[tr])
        rows.append(dict(split=sp,model=f'B3 TF-IDF LR ({cond})',fold=f,**metrics(y[te],lr.predict_proba(v.transform(tx[te]))[:,1])))
    print(sp,f,tr.sum(),te.sum(),round(time.time()-t),flush=True); save(rows,'alt_splits')
