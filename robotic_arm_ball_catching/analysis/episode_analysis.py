import csv,sys
from pathlib import Path
import numpy as np

from scenario_selection.trajectory_sampling import geometry
import json
r=list(csv.DictReader(open('results/matched_scenario_selection/evaluation_750000/episodes.csv')));rng=np.random.default_rng(108)
for c in ['nominal','familiar','unseen']:
 d={g:{int(x['scenario']):x for x in r if x['group']==g and x['condition']==c} for g in ['baseline','probly']}
 print('\n',c)
 for g in d:
  x=list(d[g].values());good=[v for v in x if int(v['caught'])];bad=[v for v in x if not int(v['caught'])];
  print(g,'successful',len(good),'velocity',np.mean([float(v['velocity_change']) for v in good]),'unsuccessful',len(bad),'velocity',np.mean([float(v['velocity_change']) for v in bad]),'uncertainty success/failure',np.mean([float(v['early_uncertainty']) for v in good]),np.mean([float(v['early_uncertainty']) for v in bad]))
 common=[i for i in d['baseline'] if int(d['baseline'][i]['caught']) and int(d['probly'][i]['caught'])];a=np.array([float(d['baseline'][i]['velocity_change']) for i in common]);b=np.array([float(d['probly'][i]['velocity_change']) for i in common]);delta=b-a;boot=np.mean(delta[rng.integers(len(delta),size=(10000,len(delta)))],axis=1);print('both caught',len(common),'means',a.mean(),b.mean(),'delta',delta.mean(),'ci',np.quantile(boot,[.025,.975]),'percent',100*(b.mean()/a.mean()-1))
 for quart in range(4):
  # quartiles from training pool, supplied from saved selection data quantiles baseline distribution
  import numpy as np
  pool=np.load('results/matched_scenario_selection/pool.npy'); edges=np.quantile([geometry(p)[0] for p in pool],[.25,.5,.75]) if quart==0 else edges
  ids=[i for i in d['baseline'] if np.searchsorted(edges,geometry(json.loads(d['baseline'][i]['release']))[0],side='right')==quart]
  print('angle band',quart,'n',len(ids),'catches',*[sum(int(d[g][i]['caught']) for i in ids) for g in d])
