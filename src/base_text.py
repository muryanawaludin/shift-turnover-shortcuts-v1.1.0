import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
from neutral import neutralise
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
d=load(); y=d.former.values
T={'orig':(d.headline+' . '+d.pros+' . '+d.cons).str.lower(),
   'neut':(d.headline_n+' . '+d.pros_n+' . '+d.cons_n)}
TF=(d.headline_f+' . '+d.pros_f+' . '+d.cons_f)  # tense-flipped original
rows=[]
for s,f,tr,te in runs(d):
    for cond,tx in T.items():
        t=time.time()
        v=TfidfVectorizer(min_df=5,max_features=100000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
        A=v.fit_transform(tx[tr]); B=v.transform(tx[te])
        lr=LogisticRegression(max_iter=1000,C=1.0,solver='liblinear'); lr.fit(A,y[tr]); p=lr.predict_proba(B)[:,1]
        r=dict(model=f'B3 TF-IDF LR ({cond})',seed=s,fold=f,**metrics(y[te],p))
        np.save(f'{WORK}/pred/B3{cond}_{s}_{f}.npy',p)
        if s==0:
            ft=TF[te] if cond=='orig' else TF[te].map(neutralise)
            pf=lr.predict_proba(v.transform(ft.str.lower()))[:,1]; r['cps']=np.abs(p-pf).mean()
        rows.append(r); print(s,f,cond,round(time.time()-t),round(r['pr_auc'],3),round(r.get('cps',np.nan),4),flush=True)
    save(rows,'base_text')
