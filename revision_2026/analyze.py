"""Connected-group, residual and external-transfer analyses of the Curie-temperature cohorts."""
import re, json, itertools, hashlib, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.stats import spearmanr,kendalltau
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT=Path(__file__).parent
DATA=ROOT.parent/'conservative_reanalysis/data'
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
PRIMARY=pd.read_csv(DATA/'strict_experimental_tc_72.csv')
LEDGER=pd.read_csv(DATA/'record_audit_141_conservative.csv')
BROADER=pd.read_csv(DATA/'strict_experimental_tc_79_broader.csv')
META=pd.read_csv(DATA/'processing_phase_annotation_seed.csv')
ELEMENT=set('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split())
RE=set('Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu'.split())
TM=set('Sc Ti V Cr Mn Fe Co Ni Cu Zn'.split())
METALLOID=set('B C Si Ge P As Sb'.split())
ALLOY=set('Li Be Na Mg Al K Ca Rb Sr Cs Ba Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi'.split())|METALLOID
# Trivalent free-ion Russell-Saunders factors; not exchange integrals; Eu2+/Yb mixed valence not modeled.
GJ={'Ce':(2.5,6/7),'Pr':(4,4/5),'Nd':(4.5,8/11),'Pm':(4,3/5),'Sm':(2.5,2/7),'Eu':(0,0),'Gd':(3.5,2),'Tb':(6,1.5),'Dy':(7.5,4/3),'Ho':(8,1.25),'Er':(7.5,6/5),'Tm':(6,7/6),'Yb':(3.5,8/7)}
DEG={e:(g-1)**2*j*(j+1) for e,(j,g) in GJ.items()}
CLASSIC=['dX','VEC','sigma','dHmix','dSmix']
PHYS=['f_RE','f_3d','f_FeCoNi','f_Mn','f_CrV','f_metalloid','dG_nominal','f_FeCoNi_x_RE','f_Mn_x_metalloid']
def normalized(s):
 s=str(s).replace('−','-').replace('·','').strip()
 # Known archived sample suffix only.
 s=re.sub(r'\(micro_\d+\)$','',s)
 # Resolve explicitly declared x or y; no free variables or eval.
 assignment=re.search(r'\(?\s*([xy])\s*=\s*(\d+(?:\.\d+)?)\s*\)?\s*$',s)
 if assignment:
  var,val=assignment.group(1),float(assignment.group(2));s=s[:assignment.start()].strip()
  s=re.sub(r'1\s*-\s*'+var,str(1-val),s)
  s=s.replace(var,str(val))
 s=re.sub(r'\s+','',s)
 # Two archived CoFeNi0.5Cr0.5-Alx records use a separator, not a negative amount.
 s=re.sub(r'^CoFeNi0\.5Cr0\.5-Al(\d+(?:\.\d+)?)$',r'CoFeNi0.5Cr0.5Al\1',s)
 # Explicit nominal at.% matrix convention archived for Fe-doped Gd36Tb20Co20Al24.
 s=re.sub(r'^\(Gd36Tb20Co20Al24\)(\d+(?:\.\d+)?)Fe',lambda m:'(Gd36Tb20Co20Al24)'+str(float(m[1])/100)+'Fe',s)
 # Comma-separated group denotes equiatomic group: 66.7 at.% shared among Fe,Mn,Ni.
 s=re.sub(r'\((Fe,Mn,Ni)\)(\d+(?:\.\d+)?)',lambda m:'(FeMnNi)'+str(float(m[2])/3),s)
 if s.startswith('Fe,Mn,Ni)'):s='('+s
 if s.startswith('GdTbDyHo)'):s='('+s
 # Wang et al. DOI 10.1002/adem.202300616 specifies (GdTbDyHo)_(100-x)Sc_x.
 # Parent ledger accidentally repeats 99.9; correct derived overlap key only, retain raw record.
 s=re.sub(r'^\(GdTbDyHo\)99\.9Sc(\d+(?:\.\d+)?)$',lambda m:'(GdTbDyHo)'+str((100-float(m[1]))/4)+'Sc'+m[1],s)
 s=re.sub(r'\((Fe,Mn,Ni)\)(\d+(?:\.\d+)?)',lambda m:'(FeMnNi)'+str(float(m[2])/3),s)
 # A generic strict tokenizer: full-string coverage, no unsupported formula silently accepted.
 toks=re.findall(r'[A-Z][a-z]?|\d+(?:\.\d+)?|\(|\)',s)
 if ''.join(toks)!=s or not toks:raise ValueError('Unresolved formula')
 i=0
 def number():
  nonlocal i
  if i<len(toks) and re.fullmatch(r'\d+(?:\.\d+)?',toks[i]):
   out=float(toks[i]);i+=1;return out
  return 1.
 def parse(nested=False):
  nonlocal i
  d=defaultdict(float)
  while i<len(toks):
   t=toks[i];i+=1
   if t==')':
    if not nested:raise ValueError('Unmatched )')
    return d
   if t=='(':
    sub=parse(True);n=number()
    for e,v in sub.items():d[e]+=n*v
   elif t in ELEMENT:d[t]+=number()
   else:raise ValueError('Invalid token')
  if nested:raise ValueError('Unclosed group')
  return d
 d=parse()
 if not d or sum(d.values())<=0:raise ValueError('Empty')
 return {e:v/sum(d.values()) for e,v in d.items() if v>0}
def canonical(d):return ';'.join(f'{e}:{v:.6f}' for e,v in sorted(d.items()))
def fam(d):return 'RE-rich' if sum(d.get(e,0) for e in RE)>=0.5-1e-9 else ('TM-metalloid' if set(d)&METALLOID else '3d-TM')
def feat(d):
 f=lambda s:sum(d.get(e,0) for e in s)
 a,b,c=f(RE),f(TM),f({'Fe','Co','Ni'})
 m,z=f({'Mn'}),f(METALLOID)
 return dict(zip(PHYS,[a,b,c,m,f({'Cr','V'}),z,sum(d.get(e,0)*v for e,v in DEG.items()),a*c,m*z]))
def add_features(df):
 rows=[]
 for x in df.itertuples():
  try:
   d=normalized(x.composition);rows.append(dict(key=canonical(d),parsed_family=fam(d),n_elements=len(d),n_principal=sum(.05-1e-9<=v<=.35+1e-9 for v in d.values()),alloy=set(d)<=ALLOY,has_3d_or_RE=bool(set(d)&(TM|RE)),**feat(d)))
  except ValueError as e:rows.append({'parse_error':str(e)})
 return pd.concat([df.reset_index(drop=True),pd.DataFrame(rows)],axis=1)
def doi_set(s):
 return {x.lower().rstrip('.,;') for x in re.findall(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+',str(s))}
# Build connected components linking publication OR identical normalized composition. All grouping is target-blind.
def groups(df):
 p=list(range(len(df)));keys={}
 def root(i):
  while p[i]!=i:p[i]=p[p[i]];i=p[i]
  return i
 for i,row in enumerate(df.itertuples()):
  for k in [('c',row.key),*[('r',r) for r in str(row.reference_id).split('|')]]:
   if k in keys:p[root(i)]=root(keys[k])
   else:keys[k]=i
 return np.array([root(i) for i in range(len(df))])
def scores(y,p):
 return dict(R2=r2_score(y,p),MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5)
def family_mean(train,test):
 return test.chemistry_family.map(train.groupby('chemistry_family').TC.mean()).fillna(train.TC.mean()).to_numpy()
def residual_fit(train,test,cols,alpha):
 # Family centering of inputs and target is fitted separately within every train split.
 mu=train.groupby('chemistry_family')[cols].mean()
 def center(d):
  o=d[cols].to_numpy().copy()
  for j,c in enumerate(cols):o[:,j]-=d.chemistry_family.map(mu[c]).fillna(train[c].mean()).to_numpy()
  return o
 y=train.TC.to_numpy()-family_mean(train,train)
 return family_mean(train,test)+make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(center(train),y).predict(center(test))
def pooled_fit(train,test,cols,alpha):
 return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(train[cols],train.TC).predict(test[cols])
ALPHAS=[.01,.1,1,10,100,1000]
def nested(df,label,models,seeds,outer_n=5):
 df=df.reset_index(drop=True);g=groups(df);assert len(set(g))>=outer_n
 print(label,'n',len(df),'unique sources',df.reference_id.nunique(),'groups',len(set(g)),flush=True)
 rows=[]; predictions=[]; ranks=[]
 for seed in seeds:
  for fold,(tr,te) in enumerate(GroupKFold(n_splits=outer_n,shuffle=True,random_state=seed).split(df,groups=g)):
   a,b=df.iloc[tr],df.iloc[te]
   assert set(g[tr]).isdisjoint(g[te])
   base=family_mean(a,b)
   for name,cols,mode in models:
    chosen=np.nan
    if mode=='base':p=base
    else:
     fit=residual_fit if mode=='resid' else pooled_fit
     inner=list(GroupKFold(n_splits=min(4,len(set(g[tr]))),shuffle=True,random_state=1000+seed*10+fold).split(a,groups=g[tr]))
     # Tune with summed inner-validation absolute error, weighted per row.
     losses=[]
     for alpha in ALPHAS:
      losses.append(sum(np.abs(a.iloc[v].TC.to_numpy()-fit(a.iloc[t],a.iloc[v],cols,alpha)).sum() for t,v in inner))
     chosen=ALPHAS[int(np.argmin(losses))];p=fit(a,b,cols,chosen)
    for i,pp,bb in zip(te,p,base):
     predictions.append({'cohort':label,'seed':seed,'fold':fold,'model':name,'source_row':df.loc[i,'source_row'],'reference_id':df.loc[i,'reference_id'],'family':df.loc[i,'chemistry_family'],'group':int(g[i]),'TC':df.loc[i,'TC'],'prediction':pp,'base':bb,'alpha':chosen})
  print(label,'seed',seed,'done',flush=True)
 pred=pd.DataFrame(predictions)
 for (seed,model),z in pred.groupby(['seed','model']):
  assert len(z)==len(df) and z.source_row.nunique()==len(df)
  rows.append(dict(cohort=label,seed=seed,model=model,scope='all',n=len(z),**scores(z.TC,z.prediction)))
  for f,w in z.groupby('family'):
   rows.append(dict(cohort=label,seed=seed,model=model,scope=f,n=len(w),**scores(w.TC,w.prediction)))
   # Unlike cross-fold pairwise scores, this assesses only pairs in the SAME held-out fold.
   pairs=[]
   for _,q in w.groupby('fold'):
    for a,b in itertools.combinations(q.itertuples(),2):
     if a.TC==b.TC:continue
     dt=a.TC-b.TC;dp=a.prediction-b.prediction
     pairs.append(0.5 if abs(dp)<1e-9 else float(dt*dp>0))
   ranks.append(dict(cohort=label,seed=seed,model=model,family=f,n=len(w),spearman=spearmanr(w.TC,w.prediction).statistic if w.prediction.nunique()>1 else np.nan,kendall=kendalltau(w.TC,w.prediction).statistic if w.prediction.nunique()>1 else np.nan,heldout_samefold_pairs=len(pairs),pair_concordance=np.mean(pairs) if pairs else np.nan))
 pred.to_csv(OUT/f'{label}_predictions.csv',index=False)
 pd.DataFrame(rows).to_csv(OUT/f'{label}_metrics.csv',index=False)
 pd.DataFrame(ranks).to_csv(OUT/f'{label}_rank_metrics.csv',index=False)
 return pred,pd.DataFrame(rows),pd.DataFrame(ranks)
def paired_boot(pred,label):
 # Conditional on fitted OOF predictions; average loss within repeated partitions first (not independent).
 z=pred.copy();z['ae']=abs(z.TC-z.prediction);z['se']=(z.TC-z.prediction)**2
 z=z.groupby(['model','group','source_row'],as_index=False)[['ae','se']].mean()
 a=z[z.model=='family_mean'][['group','source_row','ae','se']].rename(columns={'ae':'baseae','se':'basese'})
 r=[];rng=np.random.default_rng(125375)
 for model,m in z.groupby('model'):
  if model=='family_mean':continue
  h=m.merge(a,on=['group','source_row'],validate='one_to_one')
  h['da']=h.ae-h.baseae;h['ds']=h.se-h.basese
  h=h.groupby('group').agg(da=('da','sum'),ds=('ds','sum'),n=('da','size')).reset_index()
  ix=rng.integers(0,len(h),size=(10000,len(h)))
  counts=h.n.to_numpy()[ix].sum(1)
  for col in ['da','ds']:
   boot=h[col].to_numpy()[ix].sum(1)/counts
   r.append({'cohort':label,'model':model,'metric':'delta_MAE_K' if col=='da' else 'delta_MSE_K2','observed':h[col].sum()/h.n.sum(),'low':np.quantile(boot,.025),'high':np.quantile(boot,.975),'n_clusters':len(h),'conditional_bootstrap_draws':10000})
 pd.DataFrame(r).to_csv(OUT/f'{label}_paired_bootstrap.csv',index=False)
def bounds(df,label):
 rows=[]
 for key,z in df.dropna(subset=['key']).groupby('key'):
  if len(z)<2:continue
  for scope,v in [('all',z),*[(r,q) for r,q in z.groupby('reference_id')]]:
   if len(v)<2:continue
   y=v.TC.to_numpy();rows.append({'cohort':label,'scope':scope,'key':key,'n':len(v),'source_rows':';'.join(map(str,v.source_row)),'formula_examples':';'.join(v.composition),'references':';'.join(v.reference_id.unique()),'Tmin':y.min(),'Tmax':y.max(),'range_K':np.ptp(y),'oracle_MAE_K':np.mean(abs(y-np.median(y))),'oracle_MSE_K2':np.mean((y-y.mean())**2),'oracle_RMSE_K':np.std(y)})
 d=pd.DataFrame(rows);d.to_csv(OUT/f'{label}_same_composition_bounds.csv',index=False)
 if len(d):
  q=d[d.scope=='all'];print(label,'duplicate groups',len(q),'rows',q.n.sum(),'MAE LB full cohort',sum(q.n*q.oracle_MAE_K)/len(df),'RMSE LB full cohort',(sum(q.n*q.oracle_MSE_K2)/len(df))**.5,flush=True)
 return d
primary=add_features(PRIMARY);broader=add_features(BROADER);ledger=add_features(LEDGER)
for name,d in [('primary',primary),('broader',broader),('ledger',ledger)]:
 print(name,'parse failures',d.loc[d.key.isna(),'composition'].tolist(),flush=True)
 d[['source_row','composition','reference_id','TC','key','parsed_family','n_elements','n_principal',*PHYS]].to_csv(OUT/f'{name}_formula_features.csv',index=False)
 assert d.source_row.is_unique
assert primary.key.notna().all() and broader.key.notna().all() and ledger.key.notna().all()
assert (primary.parsed_family==primary.chemistry_family).all(),primary[primary.parsed_family!=primary.chemistry_family][['composition','parsed_family','chemistry_family']]
assert (broader.parsed_family==broader.chemistry_family).all()
# Audit classification consistency only (not a second human assessment).
audit=ledger.merge(META[['source_row','verification_status','target_audit_status','model_eligibility','evidence_text','thermal_state','phase_class']],on='source_row',validate='one_to_one')
audit['strict_include']=audit.audit_status.eq('include_strict_experimental_TC')
audit['broader_include']=audit.source_row.isin(broader.source_row)
audit[['source_row','composition','reference_id','TC','audit_status','strict_include','broader_include','verification_status','target_audit_status','model_eligibility','audit_note','evidence_text','thermal_state','phase_class']].to_csv(OUT/'expert_review_worksheet.csv',index=False)
assert set(audit.loc[audit.strict_include,'source_row'])==set(primary.source_row)
assert audit.broader_include.sum()==79
pd.crosstab(audit.audit_status,audit.target_audit_status).to_csv(OUT/'audit_status_crosscheck.csv')
bp=bounds(primary,'primary');bb=bounds(broader,'broader')
# Each same-source pair with different explicit metadata; only accepted strict Tc records.
m=primary.merge(META[['source_row','verification_status','thermal_state','process_route','phase_class','product_form','evidence_text']],on='source_row')
pairs=[]
for (key,ref),z in m.groupby(['key','reference_id']):
 for a,b in itertools.combinations(z.itertuples(),2):
  diff=[c for c in ['thermal_state','process_route','phase_class','product_form'] if getattr(a,c)!=getattr(b,c) and 'unknown' not in [str(getattr(a,c)),str(getattr(b,c))]]
  if diff and a.verification_status==b.verification_status=='verified':
   pairs.append({'key':key,'reference_id':ref,'row_a':a.source_row,'row_b':b.source_row,'composition':a.composition,'Tc_a':a.TC,'Tc_b':b.TC,'abs_delta':abs(a.TC-b.TC),'pair_lower_bound_MAE':abs(a.TC-b.TC)/2,'metadata_difference':';'.join(diff),'state_a':a.thermal_state,'state_b':b.thermal_state,'phase_a':a.phase_class,'phase_b':b.phase_class,'evidence_a':a.evidence_text,'evidence_b':b.evidence_text})
pd.DataFrame(pairs).to_csv(OUT/'verified_state_pairs.csv',index=False)
models=[('family_mean',[], 'base'),('pooled_classic',CLASSIC,'pool'),('residual_classic',CLASSIC,'resid'),('pooled_physics',PHYS,'pool'),('residual_physics',PHYS,'resid'),('residual_combined',CLASSIC+PHYS,'resid')]
for label,d in [('primary',primary),('broader',broader)]:
 p,metrics,ranks=nested(d,label,models,[0,1,2,3,4]);paired_boot(p,label)

# Separate external database: curation in source (not re-audit of every original paper).
raw=pd.read_csv(ROOT/'external/external_curated_tc.csv').rename(columns={'Names':'composition','Normalised Value':'TC','DOI':'doi_raw'})
raw['source_row']=np.arange(len(raw))+1
raw['TC']=pd.to_numeric(raw.TC,errors='coerce')
parsed=add_features(raw)
parsed['doi_set']=parsed.doi_raw.map(doi_set)
source_doi=set().union(*LEDGER.reference_text.map(doi_set))
(OUT/'external_overlap_audit.json').write_text(json.dumps({'source_dois':sorted(source_doi),'source_reference_count':int(LEDGER.reference_id.nunique()),'exact_composition_keys':int(ledger.key.nunique()),'unparsed_parent_rows':int(ledger.key.isna().sum())},indent=2))
orig_keys=set(ledger.key.dropna())
parsed['overlap_source']=parsed.doi_set.map(lambda s:bool(s&source_doi))
parsed['overlap_comp']=parsed.key.isin(orig_keys)
parsed['reference_id']=parsed.doi_set.map(lambda s:'|'.join(sorted(s)))
# Four+ element CCA-like nominal alloy, not a proof of HEA structure or MCE.
filters=pd.DataFrame({'parse':parsed.key.notna(),'Tc_positive_finite':np.isfinite(parsed.TC)&(parsed.TC>0),'doi_present':parsed.reference_id.ne(''),'no_source_overlap':~parsed.overlap_source,'no_exact_composition_overlap':~parsed.overlap_comp,'alloy_elements':parsed.alloy.eq(True),'at_least_four_elements':parsed.n_elements.ge(4),'magnetic_family_present':parsed.has_3d_or_RE.eq(True)})
mask=np.ones(len(parsed),dtype=bool);flow=[]
for c in filters:
 mask &= filters[c].to_numpy();flow.append({'criterion':c,'remaining':int(mask.sum())})
pd.DataFrame(flow).to_csv(OUT/'external_filter_flow.csv',index=False)
ext=parsed.loc[mask].copy();ext['chemistry_family']=ext.parsed_family
# Avoid accidental exact duplicates, retain different target values at same composition (grouped).
ext=ext.drop_duplicates(['key','reference_id','TC']).reset_index(drop=True)
flow.append({'criterion':'exact_duplicate_removal','remaining':len(ext)})
pd.DataFrame(flow).to_csv(OUT/'external_filter_flow.csv',index=False)
print('external source rows',len(raw),'eligible',len(ext),'family counts',ext.chemistry_family.value_counts().to_dict(),'distinct DOI sets',ext.reference_id.nunique(),flush=True)
# No external targets used for fitting primary models or selecting the common descriptor set.
common=[('family_mean',[],'base'),('pooled_physics',PHYS,'pool'),('residual_physics',PHYS,'resid')]
ext[['source_row','composition','reference_id','TC','key','chemistry_family','n_elements','n_principal',*PHYS]].to_csv(OUT/'external_eligible_manifest.csv',index=False)
if len(ext)>=20 and len(set(groups(ext)))>=5:
 p,metrics,ranks=nested(ext,'external',common,[0,1,2,3,4]);paired_boot(p,'external')
 # frozen HEA models transfer to external domain; hyperparameters decided on primary only by group CV.
 pred=[];g=groups(primary);inner=list(GroupKFold(n_splits=5,shuffle=True,random_state=0).split(primary,groups=g))
 for name,cols,mode in common:
  if mode=='base':pp=family_mean(primary,ext);alpha=np.nan
  else:
   fit=residual_fit if mode=='resid' else pooled_fit
   alpha=min(ALPHAS,key=lambda a:sum(abs(primary.iloc[v].TC.to_numpy()-fit(primary.iloc[t],primary.iloc[v],cols,a)).sum() for t,v in inner))
   pp=fit(primary,ext,cols,alpha)
  for i,a in enumerate(pp):pred.append({'source_row':ext.iloc[i].source_row,'model':name,'TC':ext.iloc[i].TC,'prediction':a,'family':ext.iloc[i].chemistry_family,'alpha':alpha})
 df=pd.DataFrame(pred);df.to_csv(OUT/'external_frozen_transfer_predictions.csv',index=False)
 ss=[]
 for name,z in df.groupby('model'):
  for f,t in [('all',z),*list(z.groupby('family'))]:
   if len(t)>1:ss.append(dict(model=name,scope=f,n=len(t),**scores(t.TC,t.prediction)))
 pd.DataFrame(ss).to_csv(OUT/'external_frozen_transfer_metrics.csv',index=False)
 bounds(ext,'external')
 # HEA-like five principal element subset may be too small: explicit descriptive counts only.
 
 sub=ext.loc[ext.n_principal.ge(5)].copy()
 print('external >=5 principal elements',len(sub),'groups',len(set(groups(sub))),flush=True)
 if len(sub)>=20 and len(set(groups(sub)))>=5:
  pp,mm,rr=nested(sub,'external_five_principal',common,[0,1,2,3,4]);paired_boot(pp,'external_five_principal')
 # Transfer comparison regardless of subset group count; no external fitting.
 f=df[df.source_row.isin(sub.source_row)];rows=[]
 for name,z in f.groupby('model'):
  if len(z)>1: rows.append(dict(model=name,scope='all',n=len(z),**scores(z.TC,z.prediction)))
 pd.DataFrame(rows).to_csv(OUT/'external_five_principal_frozen_transfer_metrics.csv',index=False)
else:print('Insufficient external grouped cohort; no metrics reported',flush=True)
print("ALL NEW NUMERICAL ANALYSES COMPLETE",flush=True)
