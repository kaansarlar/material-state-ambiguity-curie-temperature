"""Final robustness checks. Run from any directory: python final_checks/run_checks.py.
Derived descriptors use declared alternate constants; archived enthalpy is not an independent estimate."""
from pathlib import Path
import pandas as pd, numpy as np, itertools, json
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
ns={'__file__':str(ROOT/'analyze.py')}
exec((ROOT/'analyze.py').read_text().split('primary=add_features(PRIMARY)')[0],ns)
ns['OUT']=OUT
for k in ['groups','add_features','nested','scores','CLASSIC','PHYS','ALPHAS','family_mean','pooled_fit','GroupKFold','paired_boot']:
 globals()[k]=ns[k]
R=ROOT/'results'
const={'Al':(3,.143,1.61),'B':(3,.090,2.04),'Co':(9,.125,1.88),'Cr':(6,.125,1.66),'Cu':(11,.128,1.90),'Dy':(3,.175,1.22),'Er':(3,.174,1.24),'Fe':(8,.124,1.83),'Ga':(3,.124,1.81),'Gd':(3,.178,1.20),'Ge':(4,.123,2.01),'Ho':(3,.175,1.23),'La':(3,.188,1.10),'Mn':(7,.112,1.55),'Mo':(6,.136,2.16),'Ni':(10,.125,1.91),'P':(5,.109,2.19),'Si':(4,.117,1.90),'Tb':(3,.176,1.21),'Tm':(3,.176,1.25),'V':(5,.132,1.63),'Y':(3,.182,1.22)}
pd.DataFrame.from_dict(const,orient='index',columns=['VEC_convention','radius_nm','Pauling_chi']).rename_axis('element').to_csv(OUT/'element_constants.csv')
NEW=['key_VEC','key_delta','key_dX','key_dS']
def direct(key):
 d=dict((a,float(b)) for a,b in (x.split(':') for x in key.split(';'))); c=np.array(list(d.values())); c/=c.sum(); v,r,x=np.array([const[e] for e in d]).T
 return [c@v,100*np.sqrt(c@((1-r/(c@r))**2)),np.sqrt(c@((x-c@x)**2)),-8.314462618*(c@np.log(c))]
def med(train,test):
 return test.family.map(train.groupby('family').TC.median()).fillna(train.TC.median()).to_numpy()
def baselines(p):
 f=p[p.model=='family_mean']; rows=[]
 for (s,fold),b in f.groupby(['seed','fold']):
  a=f[(f.seed==s)&(f.fold!=fold)]; assert set(a.group).isdisjoint(b.group)
  q=b.copy();q.model='family_median';q.prediction=med(a,b);q['base']=b.prediction;rows.append(q)
 return pd.concat(rows,ignore_index=True)
def contrast(p,base):
 q=p.copy();q['ae']=abs(q.TC-q.prediction)
 a=q.groupby(['model','group','source_row'],as_index=False).ae.mean();b=a[a.model==base].rename(columns={'ae':'baseae'})[['group','source_row','baseae']]
 rows=[]
 for m,z in a.groupby('model'):
  if m==base:continue
  z=z.merge(b,on=['group','source_row'],validate='one_to_one');z['delta']=z.ae-z.baseae
  g=z.groupby('group').delta.agg(['sum','size']);rng=np.random.default_rng(125375);ix=rng.integers(0,len(g),(10000,len(g))); v=g['sum'].values[ix].sum(1)/g['size'].values[ix].sum(1)
  rows.append([m,z.delta.mean(),*np.quantile(v,[.025,.975]),len(g)])
 return pd.DataFrame(rows,columns=['model','delta_MAE_K','low','high','n_groups'])
for name,raw in [('primary',ns['PRIMARY']),('broader',ns['BROADER'])]:
 d=add_features(raw);d[NEW]=pd.DataFrame([direct(k) for k in d.key],index=d.index)
 # Independent 4 features; optional canonicalized archived enthalpy; original 5 canonicalized all descriptors.
 for c in CLASSIC:d['canonical_'+c]=d.groupby('key')[c].transform('median')
 assert d.groupby('key')[NEW+['canonical_'+c for c in CLASSIC]].nunique().max().max()==1
 d[['source_row','key','TC',*CLASSIC,*NEW,*['canonical_'+c for c in CLASSIC]]].to_csv(OUT/f'{name}_recomputed_descriptors.csv',index=False)
 models=[('family_mean',[], 'base'),('four_pooled',NEW,'pool'),('four_residual',NEW,'resid'),('four_plus_archived_H_pooled',NEW+['canonical_dHmix'],'pool'),('four_plus_archived_H_residual',NEW+['canonical_dHmix'],'resid'),('four_plus_archived_H_combined',NEW+['canonical_dHmix']+PHYS,'resid'),('canonical_archived_pooled',['canonical_'+c for c in CLASSIC],'pool')]
 p,m,_=nested(d,name+'_recomputed',models,range(5))
 old=pd.read_csv(R/f'{name}_predictions.csv');base=baselines(old);allp=pd.concat([old,base,p[p.model!='family_mean']],ignore_index=True)
 allp.to_csv(OUT/f'{name}_all_predictions.csv',index=False)
 contrast(allp,'family_median').to_csv(OUT/f'{name}_median_contrasts.csv',index=False)
 contrast(allp,'family_mean').to_csv(OUT/f'{name}_mean_contrasts.csv',index=False)
 # Same algorithm, same fold counts, seeds, grid and MAE objective: only grouping definition differs.
 original=ns['groups'];ns['groups']=lambda df:df.groupby('reference_id',sort=False).ngroup().to_numpy()
 pp,mm,_=nested(d,name+'_publication_control',[('family_mean',[],'base'),('pooled_classic',CLASSIC,'pool')],range(5));ns['groups']=original
 bpub=baselines(pp);pd.concat([pp,bpub]).to_csv(OUT/f'{name}_publication_control_predictions.csv',index=False)
 # Corpus minima by actual original feature vector vs composition key.
 coll=[]
 for mode,cols in [('nominal_key',['key']),('archived_exact_vector',CLASSIC),('independent_four',NEW)]:
  gg=d.groupby(cols,dropna=False);mae=mse=nr=ng=0
  for _,z in gg:
   y=z.TC.to_numpy();mae+=abs(y-np.median(y)).sum();mse+=((y-y.mean())**2).sum()
   if len(z)>1:nr+=len(z);ng+=1
  coll.append([mode,len(d),ng,nr,mae/len(d),np.sqrt(mse/len(d))])
 pd.DataFrame(coll,columns=['representation','N','collision_groups','collision_records','minimum_MAE','minimum_RMSE']).to_csv(OUT/f'{name}_collision_bounds.csv',index=False)
# all cohorts baseline + rank
for name in ['primary','broader','external']:
 old=pd.read_csv(R/f'{name}_predictions.csv');base=baselines(old);allp=pd.concat([old,base],ignore_index=True)
 if name=='external':
  allp.to_csv(OUT/'external_with_median_predictions.csv',index=False);contrast(allp,'family_median').to_csv(OUT/'external_median_contrasts.csv',index=False)
 met=[]
 for (s,m),z in allp.groupby(['seed','model']):met.append(dict(seed=s,model=m,**scores(z.TC,z.prediction)))
 pd.DataFrame(met).to_csv(OUT/f'{name}_baseline_metrics.csv',index=False)
 rank=[]
 for (s,m,f),z in allp.groupby(['seed','model','family']):
  for cross in [False,True]:
   pairs=[];gg=set()
   for _,q in z.groupby('fold'):
    for a,b in itertools.combinations(q.itertuples(),2):
     if a.TC==b.TC or (cross and a.group==b.group):continue
     dp=a.prediction-b.prediction;dt=a.TC-b.TC; pairs.append(.5 if abs(dp)<1e-9 else float(dp*dt>0));gg.update([a.group,b.group])
   rank.append([s,m,f,cross,len(pairs),len(gg),np.mean(pairs) if pairs else np.nan])
 pd.DataFrame(rank,columns=['seed','model','family','cross_component_only','pairs','contributing_groups','concordance']).to_csv(OUT/f'{name}_cross_component_ranking.csv',index=False)
# frozen median
fr=pd.read_csv(R/'external_frozen_transfer_predictions.csv'); print(fr.columns)
a=add_features(ns['PRIMARY'])
z=fr[fr.model=='family_mean'].copy();z['prediction']=z.family.map(a.groupby('chemistry_family').TC.median()).fillna(a.TC.median());z.model='family_median';z.to_csv(OUT/'external_frozen_median_predictions.csv',index=False)
print('FROZEN',scores(z.TC,z.prediction),flush=True)
