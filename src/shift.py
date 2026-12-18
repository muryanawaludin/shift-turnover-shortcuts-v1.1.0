"""SHIFT: hierarchical theme features (pros/cons) + ratings, task-driven level selection, LightGBM fusion."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import lightgbm as lgb
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import CountVectorizer
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import softmax
KS=[10,20,50,100,200,500]; TAUS=[0.02,0.05,0.1]; M_MICRO=2000
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True).clip(1e-9)
def gbm(seed,n=400,jobs=4): return lgb.LGBMClassifier(n_estimators=n,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,max_bin=63,verbose=-1,random_state=seed,n_jobs=jobs)

class Tree:
    """two-stage hierarchy fitted on training embeddings only"""
    def __init__(self,Etr,seed):
        km=MiniBatchKMeans(M_MICRO,batch_size=8192,n_init=1,max_iter=50,random_state=seed).fit(Etr)
        self.C=nrm(km.cluster_centers_); self.size=np.bincount(km.labels_,minlength=M_MICRO).astype(float)
        self.Z=linkage(self.C,'ward'); self.micro_tr=km.labels_; self.km=km
    def level(self,k):
        lab=fcluster(self.Z,k,'maxclust')-1; kk=lab.max()+1
        M=np.zeros((kk,self.C.shape[1]))
        np.add.at(M,lab,self.C*self.size[:,None]); return nrm(M),lab
def soft(E,M,tau): return softmax((E@M.T)/tau,axis=1).astype(np.float32)

def npmi_level(lab_micro_docs,lab,texts,k,topn=10):
    """c-TF-IDF top words per theme on training docs, then mean NPMI over themes (document co-occurrence)"""
    theme=lab[lab_micro_docs]
    cv=CountVectorizer(min_df=20,stop_words='english',binary=True,max_features=20000); D=cv.fit_transform(texts).tocsc()
    V=np.array(cv.get_feature_names_out()); n=D.shape[0]
    import scipy.sparse as sp
    T=sp.csr_matrix((np.ones(n),(theme,np.arange(n))),shape=(k,n))@D  # theme x word counts
    T=T.toarray(); tf=T/T.sum(1,keepdims=True).clip(1); idf=np.log(1+T.sum(1).mean()/T.sum(0).clip(1))
    top=np.argsort(-(tf*idf),axis=1)[:,:topn]
    words=np.unique(top); Dw=D[:,words].astype(np.float32); co=(Dw.T@Dw).toarray()/n; p=np.diag(co); idx={w:i for i,w in enumerate(words)}
    sc=[]
    for t in range(k):
        ii=[idx[w] for w in top[t]]; vals=[]
        for a in range(topn):
            for b in range(a+1,topn):
                pj=co[ii[a],ii[b]]
                vals.append(-1.0 if pj==0 else np.log(pj/(p[ii[a]]*p[ii[b]]))/(-np.log(pj)))
        sc.append(np.mean(vals))
    return float(np.mean(sc)), [list(V[top[t]]) for t in range(k)]
