"""Final reviewer-requested diagnostics. Fixed-prediction analyses, not independent refits.
Run from any directory after original and final_checks workflows.
"""
from pathlib import Path
import itertools, json, re
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score,matthews_corrcoef,confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent
B=10000
def class_metrics(z):
    y=z.target.values;p=z.pred.values
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[False,True]).ravel()
    return dict(BA=balanced_accuracy_score(y,p),MCC=matthews_corrcoef(y,p),TP=tp,TN=tn,FP=fp,FN=fn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp))
def class_baselines(train,test):
    a=train.assign(positive=train.TC.between(250,350)); b=test.copy()
    p=a.groupby('family').positive.mean(); prev=a.positive.mean(); fam=b.family.map(p).fillna(prev)
    return {'family_mean_window':b.family.map(a.groupby('family').TC.mean()).fillna(a.TC.mean()).between(250,350),
      'family_median_window':b.family.map(a.groupby('family').TC.median()).fillna(a.TC.median()).between(250,350),
      'family_prevalence_0.5':fam.ge(.5),'family_prevalence_balanced':fam.ge(prev)}
def classification():
    allrows=[]
    p=pd.read_csv(ROOT/'final_checks/primary_all_predictions.csv')
    for s,z in p[p.model.eq('family_mean')].groupby('seed'):
        for fold,te in z.groupby('fold'):
            tr=z[z.fold.ne(fold)]; assert not set(te.group)&set(tr.group)
            for m,pr in class_baselines(tr,te).items():
                q=te[['source_row','family','group','TC']].copy();q['pred']=pr.values;q['seed']=s;q['fold']=fold;q['model']=m;q['design']='connected';allrows.append(q)
    for m,src in [('pooled_classical_window','pooled_classic'),('residual_classical_window','residual_classic'),('pooled_magnetic_window','pooled_physics'),('residual_magnetic_window','residual_physics')]:
        q=p[p.model.eq(src)][['source_row','family','group','TC','prediction','seed','fold']].copy();q['pred']=q.prediction.between(250,350);q['model']=m;q['design']='connected';allrows.append(q)
    d=pd.read_csv(ROOT.parent/'conservative_reanalysis/data/strict_experimental_tc_72.csv').rename(columns={'chemistry_family':'family','reference_id':'group'});y=d.TC.between(250,350)
    clf=pd.read_csv(ROOT/'full_reproduction/strict_tc_classification/direct_classifier_oof.csv')
    folds=StratifiedGroupKFold(10,shuffle=True,random_state=42).split(d,y,d.group)
    for fold,(tr,te) in enumerate(folds,1):
        a,b=d.iloc[tr],d.iloc[te]
        assert not set(a.group)&set(b.group)
        for m,pr in class_baselines(a,b).items():
            q=b[['source_row','family','group','TC']].copy();q['pred']=pr.values;q['seed']=42;q['fold']=fold;q['model']=m;q['design']='original_direct';allrows.append(q)
        for m,z in clf[clf.source_row.isin(b.source_row)].groupby('model'):
            q=b[['source_row','family','group','TC']].merge(z[['source_row','prediction','target']],on='source_row',validate='one_to_one')
            assert np.array_equal(q.target.astype(bool),q.TC.between(250,350))
            q['pred']=q.prediction.astype(bool);q['seed']=42;q['fold']=fold;q['model']=m;q['design']='original_direct';allrows.append(q)
    p=pd.concat(allrows,ignore_index=True);p['target']=p.TC.between(250,350);p=p[['design','seed','fold','model','source_row','family','group','target','pred']]
    assert p.groupby(['design','seed','model']).source_row.nunique().eq(72).all()
    p.to_csv(OUT/'classification_predictions.csv',index=False)
    part=pd.DataFrame([dict(design=d,seed=s,model=m,**class_metrics(q)) for (d,s,m),q in p.groupby(['design','seed','model'])]);part.to_csv(OUT/'classification_partitions.csv',index=False)
    summary=part.groupby(['design','model']).agg({x:['mean','std'] for x in ['BA','MCC','TP','TN','FP','FN','sensitivity','specificity']});summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(OUT/'classification_summary.csv',index=False)
    contrasts=[]
    for design,model in [('connected','pooled_classical_window'),('original_direct','RandomForest')]:
      q=p[p.design.eq(design)].copy();q['correct']=q.target==q.pred
      for base in ['family_mean_window','family_median_window','family_prevalence_0.5','family_prevalence_balanced']:
        a=q[q.model.isin([base,model])].pivot(index=['source_row','seed','group','target'],columns='model',values='correct').reset_index();a['diff']=a[model].astype(float)-a[base].astype(float)
        sums=a.groupby(['group','target']).agg(n=('diff','size'),d=('diff','sum')).unstack(fill_value=0)
        N=sums['n'].values;D=sums['d'].values;ix=np.random.default_rng(42).integers(0,len(N),(B,len(N)));n=N[ix].sum(1);d=D[ix].sum(1);ok=(n>0).all(axis=1)
        boot=(d[ok]/n[ok]).mean(axis=1);contrasts.append(dict(design=design,model=model,baseline=base,delta_BA=(D.sum(0)/N.sum(0)).mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),valid_draws=ok.sum()))
    pd.DataFrame(contrasts).to_csv(OUT/'classification_paired_BA.csv',index=False)
def class_without_re():
    # Evaluation restricted to the two families that contain window-positive records; training sets are unchanged.
    p=pd.read_csv(OUT/'classification_predictions.csv');p=p[p.family.ne('RE-rich')]
    part=pd.DataFrame([dict(design=d,seed=s,model=m,**class_metrics(q)) for (d,s,m),q in p.groupby(['design','seed','model'])])
    s=part.groupby(['design','model']).agg({x:['mean','std'] for x in ['BA','MCC','sensitivity','specificity']});s.columns=['_'.join(c) for c in s.columns];s.reset_index().to_csv(OUT/'classification_without_RE_summary.csv',index=False)
    rows=[]
    for design in ['connected','original_direct']:
      q=p[p.design.eq(design)].copy();q['correct']=q.target==q.pred
      bases=['family_mean_window','family_median_window','family_prevalence_0.5','family_prevalence_balanced']
      for model in [m for m in q.model.unique() if m not in bases]:
       for base in bases:
        a=q[q.model.isin([base,model])].pivot(index=['source_row','seed','group','target'],columns='model',values='correct').reset_index();a['diff']=a[model].astype(float)-a[base].astype(float)
        t=a.groupby(['group','target']).agg(n=('diff','size'),d=('diff','sum')).unstack(fill_value=0);N=t['n'].values;D=t['d'].values
        ix=np.random.default_rng(42).integers(0,len(N),(B,len(N)));n=N[ix].sum(1);d=D[ix].sum(1);ok=(n>0).all(axis=1);boot=(d[ok]/n[ok]).mean(axis=1)
        rows.append(dict(design=design,model=model,baseline=base,delta_BA=(D.sum(0)/N.sum(0)).mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),groups=len(N),valid_draws=ok.sum()))
       if base==bases[-1]: # difference from an uninformative classifier with balanced accuracy 0.5
        z=q[q.model.eq(model)].assign(diff=lambda v:v.correct.astype(float));t=z.groupby(['group','target']).agg(n=('diff','size'),d=('diff','sum')).unstack(fill_value=0);N=t['n'].values;D=t['d'].values
        ix=np.random.default_rng(42).integers(0,len(N),(B,len(N)));n=N[ix].sum(1);d=D[ix].sum(1);ok=(n>0).all(axis=1);boot=(d[ok]/n[ok]).mean(axis=1)-.5
        rows.append(dict(design=design,model=model,baseline='chance_0.5',delta_BA=(D.sum(0)/N.sum(0)).mean()-.5,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),groups=len(N),valid_draws=ok.sum()))
    pd.DataFrame(rows).to_csv(OUT/'classification_without_RE_paired_BA.csv',index=False)
def frozen():
    p=pd.concat([pd.read_csv(ROOT/'results/external_frozen_transfer_predictions.csv'),pd.read_csv(ROOT/'final_checks/external_frozen_median_predictions.csv')],ignore_index=True)
    g=pd.read_csv(ROOT/'results/external_predictions.csv').drop_duplicates('source_row').set_index('source_row').group
    p['group']=p.source_row.map(g);assert p.group.notna().all()
    p['loss']=abs(p.TC-p.prediction);w=p.pivot(index='source_row',columns='model',values='loss');w['group']=g
    rng=np.random.default_rng(182);rows=[]
    for b in ['family_mean','family_median']:
      for m in ['pooled_physics','residual_physics']:
        a=w.assign(diff=w[m]-w[b]).groupby('group').agg(n=('diff','size'),ds=('diff','sum'))
        ix=rng.integers(0,len(a),size=(B,len(a)));boot=a.ds.to_numpy()[ix].sum(1)/a.n.to_numpy()[ix].sum(1)
        rows.append(dict(model=m,baseline=b,delta_MAE=(w[m]-w[b]).mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),components=len(a),draws=B))
    pd.DataFrame(rows).to_csv(OUT/'frozen_transfer_paired_MAE.csv',index=False)
    p['seed']=0;p['fold']=0
    return p
def rank_intervals(cohort,p,models):
    # All eligible pairs in each fold, weighted by resampled multiplicities of distinct components.
    p=p[p.model.isin(models)].copy(); totalgroups=sorted(p.group.unique());ids={g:i for i,g in enumerate(totalgroups)}; n=len(ids)
    rng=np.random.default_rng(278);mult=rng.multinomial(n,np.ones(n)/n,size=B).astype(float);rows=[];part=[]
    for (m,fam),z in p.groupby(['model','family']):
        vals=[];draws=[];counts=[];gcounts=[]
        for seed,q in z.groupby('seed'):
            den=np.zeros((n,n));num=den.copy();found=set()
            for _,fold in q.groupby('fold'):
                g=fold.group.map(ids).to_numpy(); y=fold.TC.to_numpy(); h=fold.prediction.to_numpy();i,j=np.triu_indices(len(fold),1)
                keep=(g[i]!=g[j])&(y[i]!=y[j]);i,j=i[keep],j[keep]
                w=(np.sign(y[i]-y[j])*np.sign(h[i]-h[j])+1)/2
                aa=np.minimum(g[i],g[j]);bb=np.maximum(g[i],g[j]);np.add.at(den,(aa,bb),1);np.add.at(num,(aa,bb),w);found.update(aa);found.update(bb)
            count=den.sum();val=num.sum()/count if count else np.nan;vals.append(val);counts.append(count);gcounts.append(len(found));part.append(dict(cohort=cohort,model=m,family=fam,seed=seed,concordance=val,pairs=count,groups=len(found)))
            # Sparse component-pair product, vectorized per draw.
            a,b=np.nonzero(den); prod=mult[:,a]*mult[:,b];d=prod@den[a,b];r=prod@num[a,b];draws.append(np.divide(r,d,out=np.full(B,np.nan),where=d>0))
        boot=np.array(draws);ok=np.isfinite(boot).all(axis=0);means=boot[:,ok].mean(axis=0)
        rows.append(dict(cohort=cohort,model=m,family=fam,concordance=np.mean(vals),lo=np.quantile(means,.025) if len(means) else np.nan,hi=np.quantile(means,.975) if len(means) else np.nan,mean_pairs=np.mean(counts),mean_groups=np.mean(gcounts),valid_draws=ok.sum(),total_draws=B))
    return rows,part
def audit():
    d=pd.read_csv(ROOT.parent/'conservative_reanalysis/data/record_audit_141_conservative.csv')
    a=pd.read_csv(ROOT.parent/'conservative_reanalysis/data/strict_experimental_tc_72.csv')
    b=pd.read_csv(ROOT.parent/'conservative_reanalysis/data/strict_experimental_tc_79_broader.csv')
    w=pd.read_csv(ROOT/'results/expert_review_worksheet.csv');z=d.merge(w[['source_row','strict_include','broader_include','verification_status','target_audit_status','model_eligibility','evidence_text','thermal_state','phase_class']],on='source_row',validate='one_to_one')
    assert len(z)==141 and d.source_row.is_unique and set(a.source_row)<=set(b.source_row)<=set(d.source_row)
    z['strict_membership_matches']=z.source_row.isin(a.source_row)==z.strict_include;z['broader_membership_matches']=z.source_row.isin(b.source_row)==z.broader_include
    z['temperature_changed_from_original']=~np.isclose(z.TC,z.TC_original,equal_nan=True);z['source_doi_present']=z.reference_text.str.contains(r'10\.\d{4,9}/',regex=True,na=False)
    z['has_archived_evidence']=z.evidence_text.fillna('').str.strip().ne('')
    z['human_second_review_status']='PENDING — no independent human adjudication'
    z['author_full_text_review_status']='COMPLETE — author-confirmed 2026-12-27'
    z['author_reported_change']='NONE — targets, compositions and cohort decisions unchanged'
    z['review_priority']=np.select([z.strict_include&z.temperature_changed_from_original,z.broader_include&~z.strict_include,z.strict_include],['1: retained corrected temperature','1: Perrin sensitivity','2: retained primary endpoint'],default='3: excluded record')
    assert z.strict_membership_matches.all() and z.broader_membership_matches.all()
    z[['source_row','composition','reference_id','reference_text','TC_original','TC','audit_status','audit_note','strict_include','broader_include','strict_membership_matches','broader_membership_matches','temperature_changed_from_original','source_doi_present','has_archived_evidence','verification_status','target_audit_status','thermal_state','phase_class','evidence_text','review_priority','human_second_review_status','author_full_text_review_status','author_reported_change']].to_csv(OUT/'author_review_141_records.csv',index=False)
    dsum=dict(records=len(z),source_units=z.reference_id.nunique(),strict=int(z.strict_include.sum()),broader=int(z.broader_include.sum()),membership_mismatches=int((~z.strict_membership_matches|~z.broader_membership_matches).sum()),changed_temperatures=int(z.temperature_changed_from_original.sum()),doi_present=int(z.source_doi_present.sum()),archived_evidence_present=int(z.has_archived_evidence.sum()),human_review_completed=0,author_full_text_review_completed_count=141,author_reported_changes=0,independent_second_reader_completed_count=0)
    (OUT/'ledger_consistency.json').write_text(json.dumps(dsum,indent=2));print(dsum)
if __name__=='__main__':
    classification();class_without_re();fp=frozen()
    args=[('primary',pd.read_csv(ROOT/'results/primary_predictions.csv'),['pooled_classic','residual_classic','pooled_physics','residual_physics','residual_combined']),('broader',pd.read_csv(ROOT/'results/broader_predictions.csv'),['pooled_classic','residual_classic','pooled_physics','residual_physics','residual_combined']),('external_local',pd.read_csv(ROOT/'results/external_predictions.csv'),['pooled_physics','residual_physics']),('external_frozen',fp,['pooled_physics','residual_physics'])]
    rows=[];parts=[]
    for c,p,m in args:
        rr,pp=rank_intervals(c,p,m);rows+=rr;parts+=pp
    pd.DataFrame(rows).to_csv(OUT/'cross_component_rank_intervals.csv',index=False);pd.DataFrame(parts).to_csv(OUT/'cross_component_rank_partitions.csv',index=False)
    audit()
