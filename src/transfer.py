"""RQ4b: transfer of the rating component Glassdoor -> Indonesia (ratings only; Indonesian data has no text)."""
import os
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
from common import *
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
G=load(); I=pd.read_csv(DATA+'/employee_reviews.csv').drop_duplicates()
MAP={'overall_rating':'overall','work_life_balance':'work_life_balance','culture_values':'culture','career_opp':'career_opp','comp_benefits':'benefit','senior_mgmt':'management'}
Gc=G.dropna(subset=list(MAP)); Xg=Gc[list(MAP)].values; yg=Gc.former.values
Xi=I[list(MAP.values())].values.astype(float); yi=I.is_resign.values
rng=np.random.RandomState(0); B=1000
def boot(p):
    firms=I.firm.values; uf=np.unique(firms); out=[]
    idx={f:np.where(firms==f)[0] for f in uf}
    for _ in range(B):
        s=np.concatenate([idx[f] for f in rng.choice(uf,len(uf))])
        if yi[s].min()!=yi[s].max(): out.append(roc_auc_score(yi[s],p[s]))
    return np.percentile(out,[2.5,97.5])
rows=[]
for name,mk in [('LR',lambda s:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))),
                ('LGBM',lambda s:lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,verbose=-1,random_state=s,n_jobs=1))]:
    P=[]
    for s in range(5):
        m=mk(s).fit(Xg,yg); P.append(m.predict_proba(Xi)[:,1])
    p=np.mean(P,0); lo,hi=boot(p)
    rows.append(dict(model=f'Glassdoor->Indonesia {name}',n_train=len(yg),n_test=len(yi),roc_auc=roc_auc_score(yi,p),pr_auc=average_precision_score(yi,p),base=yi.mean(),ci_lo=lo,ci_hi=hi))
# local model: firm-grouped CV within Indonesia
p=np.zeros(len(yi))
for tr,te in GroupKFold(5).split(Xi,yi,I.firm):
    p[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Xi[tr],yi[tr]).predict_proba(Xi[te])[:,1]
lo,hi=boot(p); rows.append(dict(model='Indonesia local LR (firm-grouped CV)',n_train=len(yi),n_test=len(yi),roc_auc=roc_auc_score(yi,p),pr_auc=average_precision_score(yi,p),base=yi.mean(),ci_lo=lo,ci_hi=hi))
r=pd.DataFrame(rows); print(r.round(3).to_string()); r.to_csv(WORK+'/res/transfer.csv',index=False)
lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
cg=lr.fit(Xg,yg)[-1].coef_[0]; ci=lr.fit(Xi,yi)[-1].coef_[0]
print(pd.DataFrame({'glassdoor':cg,'indonesia':ci},index=list(MAP)).round(3))
