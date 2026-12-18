"""Fine-tuned MiniLM-L6 classifier (text only) on a 20k training subsample, firm-grouped folds seed 0.
usage: finetune.py COND FOLD   (COND = orig | neut). Fixed hyper-parameters: lr 5e-5, batch 32, 1 epoch, max_len 128, 6% warm-up."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import sys,os,time,json,numpy as np,pandas as pd,torch
from common import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(int(os.environ.get('THREADS',3))); torch.manual_seed(0)
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
cond=sys.argv[1]; f=int(sys.argv[2]); out=f'{WORK}/res/ft_{cond}_{f}.json'
if os.path.exists(out): sys.exit()
d=pd.read_pickle(WORK+'/work.pkl'); y=d.former.values
sfx='_n' if cond=='neut' else ''
tx=(d['headline'+sfx]+' [SEP] '+d['pros'+sfx]+' [SEP] '+d['cons'+sfx]).values
rng=np.random.RandomState(1000+f); te_all=np.where(d.fold0==f)[0]; tr_all=np.where(d.fold0!=f)[0]
tr=rng.choice(tr_all,20000,replace=False); te=np.sort(rng.choice(te_all,10000,replace=False))
tok=AutoTokenizer.from_pretrained(MODEL); m=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2)
L=np.array([len(x) for x in tok(list(tx[tr]),truncation=True,max_length=128)['input_ids']])
order=rng.permutation(len(tr)); chunks=[order[i:i+1600] for i in range(0,len(order),1600)]
batches=[]
for c in chunks:
    c=c[np.argsort(L[c])]; batches+= [c[i:i+32] for i in range(0,len(c),32)]
rng.shuffle(batches)
opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=0.01); sch=get_linear_schedule_with_warmup(opt,int(0.06*len(batches)),len(batches))
t0=time.time(); m.train()
for i,b in enumerate(batches):
    enc=tok(list(tx[tr[b]]),truncation=True,max_length=128,padding=True,return_tensors='pt')
    loss=m(**enc,labels=torch.tensor(y[tr[b]])).loss; loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sch.step(); opt.zero_grad()
    if i%100==0: print(cond,f,i,len(batches),round(loss.item(),3),round(time.time()-t0),flush=True)
def predict(texts):
    m.eval(); P=[]; Lt=np.array([len(t) for t in texts]); o=np.argsort(Lt); res=np.zeros(len(texts),np.float32)
    with torch.no_grad():
        for i in range(0,len(o),128):
            ii=o[i:i+128]; enc=tok(list(texts[ii]),truncation=True,max_length=128,padding=True,return_tensors='pt')
            res[ii]=torch.softmax(m(**enc).logits,-1)[:,1].numpy()
    return res
p=predict(tx[te]); r=dict(model=f'Fine-tuned MiniLM ({cond})',cond=cond,seed=0,fold=f,n_train=len(tr),n_test=len(te),train_secs=time.time()-t0,**metrics(y[te],p))
if cond=='orig':
    txf=(d.headline_f+' [SEP] '+d.pros_f+' [SEP] '+d.cons_f).values; r['cps']=float(np.abs(p-predict(txf[te])).mean())
np.save(f'{WORK}/res/ft_{cond}_{f}_p.npy',np.vstack([te,p]))
# matched TF-IDF on the same 20k training rows and the same test rows
tl=pd.Series(tx).str.lower().to_numpy(dtype=object) if cond=='orig' else tx
v=TfidfVectorizer(min_df=5,max_features=100000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
A=v.fit_transform(tl[tr]); lr=LogisticRegression(max_iter=1000,solver='liblinear').fit(A,y[tr]); pt=lr.predict_proba(v.transform(tl[te]))[:,1]
r2=dict(model=f'TF-IDF LR 20k ({cond})',cond=cond,seed=0,fold=f,n_train=len(tr),n_test=len(te),**metrics(y[te],pt))
np.save(f'{WORK}/res/ft_{cond}_{f}_pred.npy',np.vstack([te,p,pt]))
json.dump([r,r2],open(out,'w')); print('DONE',cond,f,round(r['pr_auc'],3),round(r2['pr_auc'],3),round(time.time()-t0),flush=True)
