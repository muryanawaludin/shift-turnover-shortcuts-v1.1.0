"""Placebo test for the neutraliser N: same TF-IDF LR pipeline, a task where the tense shortcut should not carry the label.
Task: overall_rating >= 4 from text only, within current employees (and, as a check, within former employees). Same firm folds, 5 seeds x 5 folds."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
d=load(); yr=(d.overall_rating>=4).astype(int).values
T={'orig':(d.headline+' . '+d.pros+' . '+d.cons).str.lower().values,'neut':(d.headline_n+' . '+d.pros_n+' . '+d.cons_n).values}
rows=[]; out=WORK+'/res/placebo_tfidf.csv'
for s,f,tr,te in runs(d):
    for grp,g in [('current',d.former.values==0),('former',d.former.values==1)]:
        for cond,tx in T.items():
            a,b=tr&g,te&g
            v=TfidfVectorizer(min_df=5,max_features=100000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
            A=v.fit_transform(tx[a]); lr=LogisticRegression(max_iter=1000,solver='liblinear').fit(A,yr[a]); p=lr.predict_proba(v.transform(tx[b]))[:,1]
            rows.append(dict(task='placebo rating>=4',group=grp,cond=cond,seed=s,fold=f,**metrics(yr[b],p)))
    pd.DataFrame(rows).to_csv(out,index=False); print(s,f,[round(r['pr_auc'],3) for r in rows[-4:]],flush=True)
