"""Rebuild the run table with B4/B5 on both text conditions (25 runs each) and recompute the 15 planned tests
(Wilcoxon + Holm, Nadeau-Bengio corrected resampled t-test + Holm)."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pandas as pd,numpy as np,glob
from scipy import stats
R=WORK+'/res/'; a=pd.read_csv(R+'all_runs.csv')
a=a[~a.model.str.startswith('B5') & ~a.model.str.startswith('B4')]  # B4/B5 are added below for both text conditions
b4o=pd.read_csv(R+'base_lda_orig.csv').assign(model='B4 LDA(10+10) + ratings [orig text]',cond='orig')
b4n=pd.read_csv(R+'base_lda_neut.csv').assign(model='B4 LDA(10+10) + ratings',cond='neut')
b5o=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+'base_bertopic_orig_s*.csv'))]).assign(model='B5 BERTopic-style + ratings [orig text]',cond='orig')
b5n=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+'base_bertopic_neut_s*.csv'))]).assign(model='B5 BERTopic-style + ratings',cond='neut')
A=pd.concat([a,b4o,b4n,b5o,b5n],ignore_index=True); A.to_csv(WORK+'/res/all_runs_rev.csv',index=False)
S=A.groupby(['model','cond']).agg(pr=('pr_auc','mean'),pr_sd=('pr_auc','std'),roc=('roc_auc','mean'),brier=('brier','mean'),ece=('ece','mean'),n=('pr_auc','size')).round(3)
print(S.to_string()); S.to_csv(WORK+'/res/summary_rev.csv')
P=A.pivot_table(index=['seed','fold'],columns='model',values='pr_auc')
plan=[('SHIFT (k*)','B2 LGBM ratings','H1 Text adds to ratings'),
 ('SHIFT (k*) [orig text]','B2 LGBM ratings','H1 Text adds to ratings (original text)'),
 ('SHIFT (k*)','B4 LDA(10+10) + ratings','H2a Themes vs LDA'),
 ('SHIFT (k*)','B6 SBERT mean + ratings','H2a Themes vs raw embeddings'),
 ('SHIFT (k*)','B5 BERTopic-style + ratings','H2a Themes vs BERTopic-style'),
 ('SHIFT (k*) [orig text]','B4 LDA(10+10) + ratings [orig text]','H2a Themes vs LDA (original text)'),
 ('SHIFT (k*) [orig text]','B5 BERTopic-style + ratings [orig text]','H2a Themes vs BERTopic-style (original text)'),
 ('SHIFT (k*)','SHIFT (k_coh)','H2b Task-driven vs coherence level'),
 ('B8 shortcut probe','B0 majority','H3a Probe above chance'),
 ('SHIFT (k*) [orig text]','SHIFT (k*)','H3b Cost of neutralisation, SHIFT'),
 ('B3 TF-IDF LR (orig)','B3 TF-IDF LR (neut)','H3b Cost of neutralisation, TF-IDF'),
 ('SHIFT (k*)','SHIFT - hierarchy (flat k-means)','Ablation: hierarchy'),
 ('SHIFT (k*)','SHIFT - pros/cons split','Ablation: pros/cons split'),
 ('SHIFT (k*)','SHIFT text only (k*)','Ablation: ratings'),
 ('B3 TF-IDF LR (neut)','SHIFT (k*)','Exploratory: TF-IDF vs SHIFT (neutralised)')]
def holm(p):
    p=np.asarray(p); o=np.argsort(p); adj=np.empty_like(p); run=0
    for i,ix in enumerate(o): run=max(run,(len(p)-i)*p[ix]); adj[ix]=min(1,run)
    return adj
T=[]
for x,y,h in plan:
    d=(P[x]-P[y]).dropna(); J=len(d); t=d.mean()/np.sqrt((1/J+1/4)*d.var(ddof=1))
    T.append(dict(hypothesis=h,a=x,b=y,n=J,median_diff=d.median(),mean_diff=d.mean(),wins=int((d>0).sum()),p_w=stats.wilcoxon(d).pvalue,p_nb=2*stats.t.sf(abs(t),J-1)))
T=pd.DataFrame(T); T['p_w_holm']=holm(T.p_w); T['p_nb_holm']=holm(T.p_nb)
T.to_csv(WORK+'/res/tests_rev.csv',index=False)
pd.set_option('display.width',250); print(T[['hypothesis','n','median_diff','wins','p_w_holm','p_nb_holm']].round(4).to_string())
