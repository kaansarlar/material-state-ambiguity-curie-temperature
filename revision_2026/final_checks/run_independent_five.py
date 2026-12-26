"""Recalculate all five nominal descriptors, including binary mixing enthalpy.
Run after run_checks.py; input pair table extracted from matminer 0.10.1
MiedemaLiquidDeltaHf.tsv (Takeuchi and Inoue, Mater. Trans. 46, 2817, 2005).
No imputation. No target-derived features."""
from pathlib import Path
import pandas as pd,numpy as np,itertools
OUT=Path(__file__).resolve().parent
ns={'__file__':str(OUT/'run_checks.py')}
exec((OUT/'run_checks.py').read_text().split("for name,raw in")[0],ns)
ROOT=ns['ROOT']; R=ns['R']
H={(r.element_A,r.element_B):r.dH_binary_kJ_mol for r in pd.read_csv(OUT/'pair_enthalpies.csv').itertuples()}
def enthalpy(key):
 d=dict((a,float(b)) for a,b in (x.split(':') for x in key.split(';')));total=sum(d.values());d={a:v/total for a,v in d.items()}
 return sum(4*d[a]*d[b]*H[tuple(sorted((a,b)))] for a,b in itertools.combinations(d,2))
five=ns['NEW']+['key_dH']
for name,raw in [('primary',ns['ns']['PRIMARY']),('broader',ns['ns']['BROADER'])]:
 d=ns['add_features'](raw);d[ns['NEW']]=pd.DataFrame([ns['direct'](k) for k in d.key],index=d.index);d['key_dH']=d.key.map(enthalpy)
 assert d.groupby('key')[five].nunique().max().max()==1
 d[['source_row','key','TC',*ns['CLASSIC'],*five]].to_csv(OUT/f'{name}_independent_five_descriptors.csv',index=False)
 model=[('family_mean',[],'base'),('independent_five_pooled',five,'pool'),('independent_five_residual',five,'resid'),('independent_five_combined',five+ns['PHYS'],'resid')]
 p,_,_=ns['nested'](d,name+'_independent_five',model,range(5))
 old=pd.read_csv(R/f'{name}_predictions.csv')
 allp=pd.concat([old,ns['baselines'](old),p[p.model!='family_mean']],ignore_index=True)
 for b in ['family_median','family_mean']:ns['contrast'](allp,b).to_csv(OUT/f'{name}_independent_five_vs_{b}.csv',index=False)
