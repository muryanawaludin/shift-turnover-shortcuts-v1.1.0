import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pandas as pd,numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=WORK+'/res/'; d=pd.read_csv(R+'all_runs.csv'); t=pd.read_csv(R+'tests.csv')
P=d.pivot_table(index=['seed','fold'],columns='model',values='pr_auc')
out=[]
for _,r in t.iterrows():
    x=(P[r.a]-P[r.b]).dropna(); J=len(x)
    if J<10: out.append((r.hypothesis,J,np.nan,np.nan)); continue
    k=5; v=x.var(ddof=1); tt=x.mean()/np.sqrt((1/J+1/(k-1))*v); p=2*stats.t.sf(abs(tt),J-1)
    out.append((r.hypothesis,J,tt,p))
o=pd.DataFrame(out,columns=['hypothesis','n','t_nb','p_nb'])
# Holm on available
m=o.p_nb.notna(); ps=o.loc[m,'p_nb'].values; order=np.argsort(ps); adj=np.empty_like(ps); run=0
for i,ix in enumerate(order): run=max(run,(len(ps)-i)*ps[ix]); adj[ix]=min(1,run)
o.loc[m,'p_nb_holm']=adj; o.to_csv(R+'tests_nadeau_bengio.csv',index=False); print(o.round(5).to_string())
# Fig 1 dot plot
S=pd.read_csv(R+'summary.csv').set_index('model')
rows=[('B0 majority','Majority (B0)','g'),('B2 LGBM ratings','Ratings, LightGBM (B2)','g'),('B8 shortcut probe','Shortcut probe (B8)','g'),
('B5 BERTopic-style + ratings','BERTopic-style + ratings (B5)*','n'),('B4 LDA(10+10) + ratings','LDA + ratings (B4)','n'),('SHIFT (k*)','SHIFT (k*)','s'),
('B6 SBERT mean + ratings','Mean SBERT + ratings (B6)','n'),('B3 TF-IDF LR (neut)','TF-IDF LR (B3)','n'),
('SHIFT (k*) [orig text]','SHIFT (k*), original text','o'),('B3 TF-IDF LR (orig)','TF-IDF LR (B3), original text','o')]
fig,ax=plt.subplots(figsize=(7,4.2)); col={'g':'#888888','n':'#4C72B0','s':'#C44E52','o':'#DD8452'}
for i,(m,lab,c) in enumerate(rows):
    ax.errorbar(S.loc[m,'pr_auc'],i,xerr=S.loc[m,'pr_sd'],fmt='o',color=col[c],capsize=3,ms=6 if c!='s' else 8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.axvline(0.415,ls='--',color='#999',lw=1)
ax.text(0.417,len(rows)-0.6,'base rate',fontsize=8,color='#666'); ax.set_xlabel('PR-AUC (mean ± SD over 25 firm-grouped runs; *5 runs)')
ax.grid(axis='x',alpha=.3); plt.tight_layout(); plt.savefig(WORK+'/figures/fig2_main_results.png',dpi=300)
# Fig 2 k curve
L=pd.read_csv(R+'levels.csv'); K=[10,20,50,100,200,500]
fig,ax=plt.subplots(1,2,figsize=(8,3.3))
for cond,c,lab in [('neut','#4C72B0','neutralised'),('orig','#DD8452','original')]:
    y=[S.loc[f'SHIFT k={k}'+('' if cond=='neut' else ' [orig text]'),'pr_auc'] for k in K]
    ax[0].plot(K,y,'o-',color=c,label=lab)
    ax[1].plot(K,[L[L.cond==cond][f'npmi_{k}'].mean() for k in K],'o-',color=c,label=lab)
for a,yl in zip(ax,['Test PR-AUC','NPMI coherence']): a.set_xscale('log'); a.set_xticks(K); a.set_xticklabels(K); a.set_xlabel('Number of themes per segment (k)'); a.set_ylabel(yl); a.grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(WORK+'/figures/fig3_levels.png',dpi=300)
print(L.groupby('cond').kstar.value_counts().to_dict())
