"""Figure 2 (revised): PR-AUC by model, all baselines over 25 firm-grouped runs."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=pd.read_csv(WORK+'/res/summary_rev.csv').set_index('model')
rows=[('B0 majority','Majority (B0)','g'),('B2 LGBM ratings','Ratings, LightGBM (B2)','g'),('B8 shortcut probe','Shortcut probe (B8)','g'),
('B5 BERTopic-style + ratings','BERTopic-style + ratings (B5)','n'),('B4 LDA(10+10) + ratings','LDA + ratings (B4)','n'),('SHIFT (k*)','SHIFT (k*)','s'),
('B6 SBERT mean + ratings','Sentence embeddings + ratings (B6)','n'),('B3 TF-IDF LR (neut)','TF-IDF LR (B3)','n'),
('SHIFT (k*) [orig text]','SHIFT (k*), original text','o'),('B3 TF-IDF LR (orig)','TF-IDF LR (B3), original text','o')]
fig,ax=plt.subplots(figsize=(7,4.2)); col={'g':'#888888','n':'#4C72B0','s':'#C44E52','o':'#DD8452'}
for i,(m,lab,c) in enumerate(rows):
    ax.errorbar(S.loc[m,'pr'],i,xerr=S.loc[m,'pr_sd'],fmt='o',color=col[c],capsize=3,ms=6 if c!='s' else 8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.axvline(0.415,ls='--',color='#999',lw=1)
ax.text(0.417,0.35,'base rate',fontsize=8,color='#666'); ax.set_xlabel('PR-AUC (mean ± SD over 25 firm-grouped runs)')
ax.grid(axis='x',alpha=.3); plt.tight_layout(); plt.savefig(WORK+'/figures/fig2_main_results.png',dpi=300)
