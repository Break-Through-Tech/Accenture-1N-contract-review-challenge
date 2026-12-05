import sys; from pathlib import Path; H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parents[2]/'notebooks'))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import risk_rules as R, rule_validation as RV
ai=pd.read_csv(H/'ai_scores.csv'); k=pd.read_csv(H/'key.csv')
assert ai.id.is_unique and len(ai)==80 and ai.score.between(1,5).all()
d=k.merge(ai,on='id'); s=d.set_index('id').score
rep=d[d.repeat_of.notna()]; a=rep.score.values; b=s[rep.repeat_of].values
print('repeats exact',(a==b).mean(),'MAD',abs(a-b).mean())
m=d[d.repeat_of.isna()].reset_index(drop=True); print('n',len(m),'contracts',m.contract_id.nunique())
m['w']=m.category.map(lambda c:R.RULES[c]['weight'])
def stats(col):
    f=lambda i:spearmanr(m.loc[i,col],m.loc[i,'score'])[0]
    g=lambda i:RV.weighted_kappa(m.loc[i,col].round().astype(int),m.loc[i,'score'])
    return f(m.index),RV.cluster_bootstrap_interval(f,m.contract_id,reps=2000),g(m.index),RV.cluster_bootstrap_interval(g,m.contract_id,reps=2000)
for col in ('rule_score','w'): print(col,stats(col))
diff=lambda i:spearmanr(m.loc[i,'rule_score'],m.loc[i,'score'])[0]-spearmanr(m.loc[i,'w'],m.loc[i,'score'])[0]
print('full-weightonly',diff(m.index),RV.cluster_bootstrap_interval(diff,m.contract_id,reps=2000))
bk=lambda x:pd.Series(x).map(lambda v:R.risk_bucket(int(round(v)))).value_counts().to_dict()
print('buckets rules',bk(m.rule_score),'ai',bk(m.score))
g=m.groupby('category').agg(n=('score','size'),weight=('w','first'),rule=('rule_score','mean'),ai=('score','mean'))
g['rule_minus_ai']=g.rule-g.ai; print(g.round(2).sort_values('rule_minus_ai').to_string())
m['dir']=np.sign(m.rule_score-m.w).map({1:'up',-1:'down',0:'none'})
print(m.groupby('dir').score.agg(['size','mean']).round(2)); m['ai_minus_w']=m.score-m.w
print('AI minus weight by signal dir',m.groupby('dir').ai_minus_w.mean().round(2).to_dict())
for c in ('Uncapped Liability','Renewal Term'): print(c,m[m.category==c][['rule_score','score']].values.tolist())
print(m.groupby('favours').score.agg(['size','mean']).round(2))
print('overall mean rule',m.rule_score.mean().round(2),'ai',m.score.mean().round(2))
