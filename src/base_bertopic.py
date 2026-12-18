"""B5: BERTopic-style flat topics (UMAP 5d + HDBSCAN on SBERT embeddings, hard topic one-hot) + ratings. usage: base_bertopic.py COND SEED"""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import umap, hdbscan, lightgbm as lgb
d=load(); y=d.former.values; R=ratings_X(d).values.astype(np.float32)
cond=sys.argv[1]; sfx='_n' if cond=='neut' else ''
E={seg:np.load(f'{WORK}/emb/{seg}{sfx}.npy').astype(np.float32) for seg in ['pros','cons']}
s=int(sys.argv[2]); rows=[]
for _,f,tr,te in runs(d,seeds=[s]):
    t=time.time(); rng=np.random.RandomState(s*10+f); feats=[]; ntop={}
    sub=rng.choice(np.where(tr)[0],30000,replace=False)
    for seg,X in E.items():
        um=umap.UMAP(n_neighbors=15,n_components=5,min_dist=0.0,metric='cosine',random_state=s*10+f,low_memory=True).fit(X[sub])
        hd=hdbscan.HDBSCAN(min_cluster_size=100,metric='euclidean',prediction_data=True).fit(um.embedding_)
        U=um.transform(X); bad=~np.isfinite(U).all(1); U[bad]=0; lab,_=hdbscan.approximate_predict(hd,U); lab[bad]=-1; print(seg,"non-finite UMAP rows",int(bad.sum()),flush=True)
        k=lab.max()+1; ntop[seg]=int(k); oh=np.zeros((len(X),k+1),np.float32); oh[np.arange(len(X)),lab+1]=1; feats.append(oh)
    Z=np.hstack([R]+feats)
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,verbose=-1,random_state=s,n_jobs=2).fit(Z[tr],y[tr])
    p=m.predict_proba(Z[te])[:,1]; np.save(f'{WORK}/pred/B5{cond}_{s}_{f}.npy',p)
    rows.append(dict(model=f'B5 BERTopic-style + ratings ({cond})',seed=s,fold=f,n_topics_pros=ntop['pros'],n_topics_cons=ntop['cons'],**metrics(y[te],p)))
    print(f,ntop,round(time.time()-t),round(rows[-1]['pr_auc'],3),flush=True); save(rows,f'base_bertopic_{cond}_s{s}')
