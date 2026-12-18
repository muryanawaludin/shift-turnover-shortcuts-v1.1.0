"""Encode tense-flipped text (and its neutralised version) for the first 20k rows, for CPS."""
import os
import sys, numpy as np, pandas as pd, torch; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL; torch.set_num_threads(4)
from neutral import neutralise
from sentence_transformers import SentenceTransformer
m=SentenceTransformer(MODEL,device='cpu'); m.max_seq_length=64
d=pd.read_pickle(WORK+'/work.pkl').head(20000)
for seg in ['pros','cons']:
    for suf,txt in [('_f',d[seg+'_f']),('_fn',d[seg+'_f'].map(neutralise))]:
        e=m.encode(txt.fillna('').str.slice(0,600).tolist(),batch_size=256,normalize_embeddings=True,show_progress_bar=False).astype(np.float16)
        np.save(f'{WORK}/emb/{seg}{suf}_000.npy',e); print(seg,suf,flush=True)
