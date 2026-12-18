import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
"""Resumable SBERT encoding (all-MiniLM-L6-v2, local copy) of review segments, saved as float16 chunks."""
import os, sys, time, numpy as np, pandas as pd, torch
torch.set_num_threads(int(os.environ.get('THREADS','4')))
from sentence_transformers import SentenceTransformer
m=SentenceTransformer(MODEL,device='cpu'); m.max_seq_length=64
d=pd.read_pickle(WORK+'/work.pkl'); N=len(d); CH=20000
os.makedirs(WORK+'/emb',exist_ok=True)
for col in sys.argv[1:]:
    txt=d[col].fillna('').astype(str).str.slice(0,600).tolist()
    for i in range(0,N,CH):
        f=f'{WORK}/emb/{col}_{i//CH:03d}.npy'
        if os.path.exists(f): continue
        t=time.time()
        # sort by length within chunk for speed
        chunk=txt[i:i+CH]; order=np.argsort([len(x) for x in chunk]); e=np.zeros((len(chunk),384),np.float16)
        e[order]=m.encode([chunk[j] for j in order],batch_size=256,normalize_embeddings=True,show_progress_bar=False).astype(np.float16)
        np.save(f+'.tmp.npy',e); os.replace(f+'.tmp.npy',f)
        print(col,i,round(len(chunk)/(time.time()-t)),'sent/s',flush=True)
    np.save(f'{WORK}/emb/{col}.npy',np.vstack([np.load(f'{WORK}/emb/{col}_{k:03d}.npy') for k in range((N+CH-1)//CH)]))
    print('done',col,flush=True)
