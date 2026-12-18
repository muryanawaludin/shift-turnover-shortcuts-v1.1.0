"""Aggregate all runs, paired Wilcoxon tests with Holm correction, stability of explanations."""
import os
import sys, glob, pickle, itertools; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
from scipy.stats import wilcoxon, spearmanr
from scipy.optimize import linear_sum_assignment
rows=[]
for f in ['base_tab','base_text']:  # B4/B5 are added in tests_v11.py
    p=f'{WORK}/res/{f}.csv'
    if os.path.exists(p): r=pd.read_csv(p); r['cond']=r.model.str.contains(r'\(neut\)').map({True:'neut',False:'orig'}); rows.append(r)
SH=[pickle.load(open(p,'rb')) for p in sorted(glob.glob(WORK+'/res/shift_*.pkl'))]
for x in SH:
    r=pd.DataFrame(x['rows']); r['model']=r.model.where(r.cond=='neut',r.model+' [orig text]'); rows.append(r)
A=pd.concat(rows,ignore_index=True)
A.to_csv(WORK+'/res/all_runs.csv',index=False)
summ=A.groupby('model').agg(n=('pr_auc','size'),pr_auc=('pr_auc','mean'),pr_sd=('pr_auc','std'),roc_auc=('roc_auc','mean'),roc_sd=('roc_auc','std'),brier=('brier','mean'),ece=('ece','mean')).sort_values('pr_auc',ascending=False)
print(summ.round(3).to_string()); summ.to_csv(WORK+'/res/summary.csv')
P=A.pivot_table(index=['seed','fold'],columns='model',values='pr_auc')
def test(a,b,alt='greater'):
    x=P[[a,b]].dropna(); dlt=x[a]-x[b]
    st=wilcoxon(dlt,alternative=alt); n=len(dlt); rpos=((dlt>0).sum()-(dlt<0).sum())/n
    rb=1-2*min(st.statistic, n*(n+1)/2-st.statistic)/(n*(n+1)/2)  # matched-pairs rank-biserial magnitude
    return dict(a=a,b=b,n=n,median_diff=dlt.median(),mean_diff=dlt.mean(),wins=int((dlt>0).sum()),p=st.pvalue,rank_biserial=np.sign(dlt.median())*rb)
plan=[('SHIFT (k*)','B2 LGBM ratings','H1 text adds to ratings (neutralised)'),
      ('SHIFT (k*) [orig text]','B2 LGBM ratings','H1 text adds to ratings (original)'),
      ('SHIFT (k*)','B4 LDA(10+10) + ratings','H2a hierarchy vs LDA'),
      ('SHIFT (k*)','B6 SBERT mean + ratings','H2a hierarchy vs raw embedding'),
      ('SHIFT (k*)','B5 BERTopic-style + ratings','H2a hierarchy vs flat BERTopic'),
      ('SHIFT (k*) [orig text]','B4 LDA(10+10) + ratings','H2a hierarchy vs LDA (both original text)'),
      ('SHIFT (k*) [orig text]','B5 BERTopic-style + ratings','H2a hierarchy vs BERTopic (both original text)'),
      ('SHIFT (k*)','SHIFT (k_coh)','H2b task-driven vs coherence level'),
      ('B8 shortcut probe','B0 majority','H3a shortcut probe above chance'),
      ('SHIFT (k*) [orig text]','SHIFT (k*)','H3b cost of neutralisation (SHIFT)'),
      ('B3 TF-IDF LR (orig)','B3 TF-IDF LR (neut)','H3b cost of neutralisation (TF-IDF)'),
      ('SHIFT (k*)','SHIFT - hierarchy (flat k-means)','Ablation: hierarchy'),
      ('SHIFT (k*)','SHIFT - pros/cons split','Ablation: pros/cons split'),
      ('SHIFT (k*)','SHIFT text only (k*)','Ablation: ratings'),
      ('B3 TF-IDF LR (neut)','SHIFT (k*)','Exploratory: TF-IDF vs SHIFT (neutralised)')]
T=[]
for a,b,h in plan:
    if a in P and b in P: T.append({'hypothesis':h,**test(a,b,'two-sided')})
T=pd.DataFrame(T)
if len(T):
    o=np.argsort(T.p.values); m=len(T); adj=np.zeros(m); run=0
    for i,j in enumerate(o): run=max(run,min(1,(m-i)*T.p.values[j])); adj[j]=run
    T['p_holm']=adj
print(T.round(4).to_string()); T.to_csv(WORK+'/res/tests.csv',index=False)
# level selection and coherence
ex=[(x['rows'][0]['cond'],x['rows'][0]['seed'],x['rows'][0]['fold'],x['extra']) for x in SH]
L=pd.DataFrame([dict(cond=c,seed=s,fold=f,kstar=e['kstar'],kcoh=e['kcoh'],tau=e['tau'],secs=e['secs'],cps=e.get('cps',np.nan),
    rating_block=e['shap']['rating_block'],theme_block=e['shap']['theme_block'],**{f'npmi_{k}':v for k,v in e['npmi'].items()},
    **{f'inner_{k}':v[0] for k,v in e['inner'].items()}) for c,s,f,e in ex])
L.to_csv(WORK+'/res/levels.csv',index=False)
print(L.groupby('cond')[['kstar','kcoh']].agg(lambda v:v.value_counts().to_dict()))
print(L.groupby('cond')[['tau','secs','cps','rating_block','theme_block']+[c for c in L if c.startswith('npmi')]].mean().round(3).T)
# explanation stability (neut, k*): align themes across runs by centroid cosine (Hungarian) when k* equal
st=[]
N=[e for c,s,f,e in ex if c=='neut']; meta=[(s,f) for c,s,f,e in ex if c=='neut']
for (i,a),(j,b) in itertools.combinations(enumerate(N),2):
    if a['kstar']!=b['kstar']: continue
    nr=a['shap']['nr']; ia=a['shap']['mean_abs']; ib=b['shap']['mean_abs']; va=[ia[:nr]]; vb=[ib[:nr]]; off=nr
    for seg in ['pros','cons']:
        Ca=a['centroids'][seg].astype(np.float32); Cb=b['centroids'][seg].astype(np.float32); k=len(Ca)
        r_,c_=linear_sum_assignment(-(Ca@Cb.T)); va.append(ia[off:off+k][r_]); vb.append(ib[off:off+k][c_]); off+=k
    va=np.concatenate(va); vb=np.concatenate(vb)
    t10=lambda v:set(np.argsort(-v)[:10])
    st.append(dict(pair=(meta[i],meta[j]),same_seed=meta[i][0]==meta[j][0],spearman=spearmanr(va,vb).statistic,jaccard10=len(t10(va)&t10(vb))/len(t10(va)|t10(vb))))
S=pd.DataFrame(st)
if len(S): print('stability pairs',len(S)); print(S.groupby('same_seed')[['spearman','jaccard10']].agg(['mean','std','size']).round(3)); S.to_csv(WORK+'/res/stability.csv',index=False)
