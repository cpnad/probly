import sys,json,hashlib,collections,gzip
from pathlib import Path
import numpy as np

from scenario_selection.selection import candidates,ROOT
OUT=ROOT / "results/matched_scenario_selection"
from scenario_selection.trajectory_sampling import geometry
pool=np.load(OUT/'pool.npy'); geo=np.array([geometry(x) for x in pool]); edges=np.quantile(geo[:,0],[.25,.5,.75]); bins=np.searchsorted(edges,geo[:,0],side='right')
records=[]; mismatches=0
for m in range(3):
 def load(g):
  with gzip.open(OUT/g/f'member_{m}'/'selections.jsonl.gz', 'rt') as f:return {tuple(x['key']):x for x in map(json.loads,f)}
 b=load('baseline');p=load('probly')
 for key in b.keys() & p.keys():
  x,y=b[key],p[key]; specs=candidates(pool,key)
  h=hashlib.sha256(json.dumps(specs).encode()).hexdigest()
  if h!=x['batch_sha256'] or h!=y['batch_sha256']:mismatches+=1;continue
  pair=[]
  for z in (x,y):
   spec=specs[z['selected']];ix=spec['index']; pair.append([ix,*geo[ix],bins[ix],*spec['physics'].values(),y['scores'][z['selected']]])
  records.append([*key,*pair[0],*pair[1]])
a=np.array(records); Path('outputs/analysis').mkdir(parents=True, exist_ok=True); np.save('outputs/analysis/matched_selections.npy',a)
print('shape',a.shape,'mismatches',mismatches,'columns key 3 then index angle radius speed band friction restitution noise disturbance score each')
for j,name in enumerate(['index','angle','radius','speed','band','friction','restitution','noise','disturbance','score']):
 x,y=a[:,3+j],a[:,13+j];print(name, 'baseline',round(x.mean(),6),'probly',round(y.mean(),6),'delta',round((y-x).mean(),6),'sd',round(x.std(),6),round(y.std(),6))
for group,offset in [('baseline',3),('probly',13)]:
 ix=a[:,offset].astype(int);cnt=np.bincount(ix,minlength=len(pool)); prob=cnt[cnt>0]/len(ix); print(group,'unique',len(prob),'effective_indices',np.exp(-(prob*np.log(prob)).sum()),'band',np.bincount(a[:,offset+4].astype(int),minlength=4)/len(ix))
for stage in [0,4,9,14]:
 t=a[a[:,1]==stage];print('stage',stage,'n',len(t),'angle',t[:,4].mean(),t[:,14].mean(),'radius',t[:,5].mean(),t[:,15].mean(),'speed',t[:,6].mean(),t[:,16].mean(),'scores',t[:,12].mean(),t[:,22].mean())
