from pathlib import Path
import pandas as pd,numpy as np
OUT=Path(__file__).resolve().parent
p=pd.read_csv(OUT/'external_new_predictions.csv');p['loss']=abs(p.TC-p.prediction)
a=p.groupby(['model','group','source_row']).loss.mean().reset_index()
b=a[a.model=='magnetic_proxy'][['group','source_row','loss']].rename(columns={'loss':'base'})
rows=[]
for m,z in a.groupby('model'):
 if m=='magnetic_proxy':continue
 q=z.merge(b,on=['group','source_row'],validate='one_to_one');q['delta']=q.loss-q.base
 gg=q.groupby('group').delta.agg(['sum','size','mean']);n=len(gg);ix=np.random.default_rng(125375).integers(0,n,(10000,n))
 for w,v,boot in [('record',q.delta.mean(),gg['sum'].values[ix].sum(1)/gg['size'].values[ix].sum(1)),('equal_group',gg['mean'].mean(),gg['mean'].values[ix].mean(1))]:
  rows.append([m,w,v,*np.quantile(boot,[.025,.975])])
pd.DataFrame(rows,columns=['model','weighting','delta_vs_pooled_magnetic','lo','hi']).to_csv(OUT/'external_vs_magnetic.csv',index=False)
for c in ['primary','broader','external']:
 q=pd.read_csv(OUT/f'{c}_new_predictions.csv').query("model=='nearest_neighbor'")
 print(c,q.nearest_distance.describe().to_dict(), 'near<0.1', (q.nearest_distance<.1).mean())
