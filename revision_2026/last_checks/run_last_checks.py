"""Additional exploratory checks. Run after original and reviewer_extension workflows."""
from pathlib import Path
import itertools, json
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error,r2_score
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent; V=OUT/'vendor'
ELEMENTS='H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split()
PHYS=['f_RE','f_3d','f_FeCoNi','f_Mn','f_CrV','f_metalloid','dG_nominal','f_FeCoNi_x_RE','f_Mn_x_metalloid']
ALPHAS=[.01,.1,1,10,100,1000]
def prop(f):
 return dict(zip(ELEMENTS,[float(x.strip()) if x.strip() not in ['Missing',''] else np.nan for x in (V/f).read_text().splitlines()]))
col=prop('Column.table');rad=prop('CovalentRadius.table');chi=prop('Electronegativity.table')
val={e:(x-10 if x>=13 else x) for e,x in col.items()}
h=pd.read_csv(V/'MiedemaLiquidDeltaHf.tsv',sep=r'\s+')
H={tuple(sorted((a,b))):float(v) for a,b,v in h.itertuples(index=False,name=None)}
def fractions(key):
 a=dict((e,float(x)) for e,x in (s.split(':') for s in key.split(';')))
 return {e:x/sum(a.values()) for e,x in a.items() if x>0}
def features(d):
 z=[]
 for key in d.key:
  a=fractions(key);es=list(a);c=np.array(list(a.values()));vv=np.array([val[e] for e in es]);rr=np.array([rad[e] for e in es]);xx=np.array([chi[e] for e in es])
  assert np.isfinite([*vv,*rr,*xx]).all()
  z.append([c@vv,100*np.sqrt(c@((1-rr/(c@rr))**2)),np.sqrt(c@((xx-c@xx)**2)),4*sum(a[e]*a[f]*H[tuple(sorted((e,f)))] for e,f in itertools.combinations(es,2)),-8.314462618*c@np.log(c)])
 return np.array(z),np.array([[fractions(k).get(e,0) for e in ELEMENTS] for k in d.key])
def data(name):
 f=ROOT/'results'/('external_eligible_manifest.csv' if name=='external' else f'{name}_formula_features.csv')
 d=pd.read_csv(f).rename(columns={'chemistry_family':'family','parsed_family':'family'})
 # source predictions hold canonical partition/family/group data.
 if name=='external':p=pd.read_csv(ROOT/'final_checks/external_with_median_predictions.csv')
 else:p=pd.read_csv(ROOT/f'final_checks/{name}_all_predictions.csv')
 q=p[(p.model=='family_mean') & (p.seed==0)][['source_row','group','family','TC']]
 d=d.drop(columns=['family','TC']).merge(q,on='source_row',validate='one_to_one')
 assert len(d)==len(q)
 X,F=features(d);return d,p,X,F
def fit(X,y,fa,tr,te,alpha,resid=False):
 if not resid:return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X[tr],y[tr]).predict(X[te])
 mu={f:(X[tr][fa[tr]==f].mean(axis=0),y[tr][fa[tr]==f].mean()) for f in set(fa[tr])}
 fallback=(X[tr].mean(axis=0),y[tr].mean())
 def center(ix):
  mm=[mu.get(f,fallback) for f in fa[ix]]
  return X[ix]-np.array([m[0] for m in mm]),np.array([m[1] for m in mm])
 a,b=center(tr);c,d=center(te)
 return d+make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(a,y[tr]-b).predict(c)
def nn(F,y,fa,tr,te):
 dist=cdist(F[te],F[tr],metric='cityblock')/2;pred=[];nearest=[]
 for j,i in enumerate(te):
  ok=fa[tr]==fa[i]
  if not ok.any():ok=np.ones(len(tr),dtype=bool)
  dd=np.min(dist[j,ok]);ties=ok&np.isclose(dist[j],dd,atol=1e-10,rtol=0)
  pred.append(y[tr][ties].mean());nearest.append(dd)
 return np.array(pred),np.array(nearest)
def fit_cohort(name,d,p,X,F):
 y=d.TC.to_numpy();fa=d.family.to_numpy();g=d.group.to_numpy();rows=[]
 specs=[('raw_fraction',F,False),('classical_five_alt',X,False),('magnetic_proxy',d[PHYS].to_numpy(),False),('raw_fraction_residual',F,True),('classical_five_alt_residual',X,True),('magnetic_proxy_residual',d[PHYS].to_numpy(),True)]
 # all folds are copied from archived OOF. Fit all representations only for external; internal NN only.
 for seed,z in p[p.model=='family_mean'].groupby('seed'):
  for fold,zz in z.groupby('fold'):
   te=np.flatnonzero(d.source_row.isin(zz.source_row));tr=np.flatnonzero(~d.source_row.isin(zz.source_row));assert set(g[tr]).isdisjoint(g[te])
   val,dist=nn(F,y,fa,tr,te)
   outputs=[('nearest_neighbor',val,np.nan,dist)]
   if name=='external':
    inner=list(GroupKFold(n_splits=4,shuffle=True,random_state=1000+seed*10+fold).split(tr,groups=g[tr]))
    for model,mat,resid in specs:
     alpha=min(ALPHAS,key=lambda a:sum(abs(y[tr[v]]-fit(mat,y,fa,tr[t],tr[v],a,resid)).sum() for t,v in inner))
     outputs.append((model,fit(mat,y,fa,tr,te,alpha,resid),alpha,np.full(len(te),np.nan)))
   for model,pr,alpha,dd in outputs:
    for i,h,dis in zip(te,pr,dd):rows.append((name,seed,fold,model,d.source_row.iloc[i],fa[i],g[i],y[i],h,alpha,dis))
 a=pd.DataFrame(rows,columns=['cohort','seed','fold','model','source_row','family','group','TC','prediction','alpha','nearest_distance'])
 a.to_csv(OUT/f'{name}_new_predictions.csv',index=False)
 return a
def boot(p,cohort):
 p=p.copy();p['loss']=abs(p.TC-p.prediction)
 a=p.groupby(['model','group','source_row']).loss.mean().reset_index()
 b=a[a.model=='family_median'][['group','source_row','loss']].rename(columns={'loss':'base'})
 out=[];part=[]
 for m,z in a.groupby('model'):
  if m=='family_median':continue
  q=z.merge(b,on=['group','source_row'],validate='one_to_one');assert len(q)==len(b)
  q['delta']=q.loss-q.base;gg=q.groupby('group').delta.agg(['sum','size','mean']);n=len(gg)
  ix=np.random.default_rng(125375).integers(0,n,(10000,n))
  for weighting,obs,vals in [('record',q.delta.mean(),gg['sum'].values[ix].sum(1)/gg['size'].values[ix].sum(1)),('equal_group',gg['mean'].mean(),gg['mean'].values[ix].mean(1))]:
   out.append([cohort,m,weighting,obs,*np.quantile(vals,[.025,.975]),n])
 for (m,s),z in p.groupby(['model','seed']):
  part.append([cohort,m,s,z.loss.mean(),z.groupby('group').loss.mean().mean(),r2_score(z.TC,z.prediction)])
 return out,part
def rank(p,d,F,name):
 # Distance of two test alloys: total variation in normalized fractions. Predefined bins, no labels used.
 idx={s:i for i,s in enumerate(d.source_row)};D=cdist(F,F,'cityblock')/2; groups=sorted(d.group.unique()); ids={g:i for i,g in enumerate(groups)}
 n=len(groups); mult=np.random.default_rng(278).multinomial(n,np.ones(n)/n,size=10000)
 rows=[]
 for model,z in p.groupby('model'):
  for fam in ['all','3d-TM','RE-rich','TM-metalloid']:
   sub=z if fam=='all' else z[z.family==fam]
   for label,lo,hi in [('near',0,.1),('middle',.1,.25),('far',.25,1.000001)]:
    parts=[];boots=[];counts=[];ns=[]
    for seed,q in sub.groupby('seed'):
     den=np.zeros((n,n));num=den.copy()
     for (_,f),t in q.groupby(['fold','family']):
      g=t.group.map(ids).to_numpy();y=t.TC.to_numpy();h=t.prediction.to_numpy();ii=t.source_row.map(idx).to_numpy();i,j=np.triu_indices(len(t),1);dist=D[ii[i],ii[j]]
      keep=(g[i]!=g[j])&(y[i]!=y[j])&(dist>=lo-1e-10)&(dist<hi-1e-10);i,j=i[keep],j[keep]
      w=(np.sign(y[i]-y[j])*np.sign(h[i]-h[j])+1)/2;aa=np.minimum(g[i],g[j]);bb=np.maximum(g[i],g[j]);np.add.at(den,(aa,bb),1);np.add.at(num,(aa,bb),w)
     count=den.sum();counts.append(count);a,b=np.nonzero(den);ns.append(len(set(a)|set(b)))
     if count==0:continue
     parts.append(num.sum()/count);prod=mult[:,a]*mult[:,b];tot=prod@den[a,b];boots.append(np.divide(prod@num[a,b],tot,out=np.full(10000,np.nan),where=tot>0))
    valid=0;ci=[np.nan,np.nan]
    if boots:
     ar=np.asarray(boots);ok=np.isfinite(ar).all(axis=0);valid=int(ok.sum())
     if valid:ci=np.quantile(ar[:,ok].mean(axis=0),[.025,.975])
    rows.append([name,model,fam,label,len(parts),np.mean(counts),np.mean(ns),np.mean(parts) if parts else np.nan,*ci,valid])
 return rows
allb=[];allpart=[];allrank=[]
for name in ['primary','broader','external']:
 d,p,X,F=data(name);new=fit_cohort(name,d,p,X,F)
 keep=['family_mean','family_median','pooled_classic','residual_classic','pooled_physics','residual_physics','residual_combined']
 pp=pd.concat([p[p.model.isin(keep)],new],ignore_index=True)
 if name=='external':
  pd.DataFrame(X,columns=['VEC','delta_covalent','delta_chi','dHmix','dSmix']).assign(source_row=d.source_row).to_csv(OUT/'external_classical_five.csv',index=False)
  for a,b in [('magnetic_proxy','pooled_physics'),('magnetic_proxy_residual','residual_physics')]:
   aa=pp[pp.model==a].merge(pp[pp.model==b],on=['seed','fold','source_row'])
   assert np.allclose(aa.prediction_x,aa.prediction_y,atol=1e-8),np.max(abs(aa.prediction_x-aa.prediction_y))
 b,s=boot(pp,name);allb+=b;allpart+=s
 models=['nearest_neighbor','pooled_classic','residual_physics'] if name!='external' else ['nearest_neighbor','pooled_physics','residual_physics','raw_fraction','classical_five_alt']
 allrank+=rank(pp[pp.model.isin(models)],d,F,name)
 print(name,'done',flush=True)
pd.DataFrame(allb,columns=['cohort','model','weighting','delta_vs_median','lo','hi','groups']).to_csv(OUT/'paired_weighting.csv',index=False)
p=pd.DataFrame(allpart,columns=['cohort','model','seed','record_MAE','equal_group_MAE','R2']);p.to_csv(OUT/'partition_metrics.csv',index=False);p.groupby(['cohort','model']).agg({'record_MAE':['mean','std'],'equal_group_MAE':['mean','std'],'R2':['mean','std']}).to_csv(OUT/'summary.csv')
pd.DataFrame(allrank,columns=['cohort','model','family','distance_bin','partitions_with_pairs','mean_pairs','mean_groups','concordance','lo','hi','valid_bootstrap']).to_csv(OUT/'distance_ranking.csv',index=False)
print('Completed')
