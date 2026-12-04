import csv,json,numpy as np
from collections import defaultdict
s=np.load('results/analysis/matched_selections.npy');rng=np.random.default_rng(42)
for j,name,lo,hi in [(5,'friction',.35,1.25),(6,'restitution',.1,.4),(7,'noise',0,.012),(8,'disturbance',0,.6)]:
 print('physics',name)
 for o in [3,13]:
  x=s[:,o+j];counts=np.histogram(x,np.linspace(lo,hi,5))[0]/len(x);print(np.round(counts,4))
rows=list(csv.DictReader(open('results/analysis/replayed_metrics.csv'))); old=list(csv.DictReader(open('results/matched_scenario_selection/evaluation_750000/episodes.csv')))
oldmap={(r['group'],r['condition'],r['scenario']):r for r in old};print('replication',max(abs(float(x['velocity_change'])-float(oldmap[x['group'],x['condition'],x['scenario']]['velocity_change'])) for x in rows),sum(x['caught']!=oldmap[x['group'],x['condition'],x['scenario']]['caught'] for x in rows))
for c in ['nominal','familiar','unseen']:
 print('condition',c)
 d={g:{x['scenario']:x for x in rows if x['group']==g and x['condition']==c} for g in ['baseline','probly']}
 for metric in ['moves','move_fraction','mean_speed','max_yaw','command_yaw_change','length','velocity_change']:
  x=np.array([float(d['baseline'][str(i)][metric]) for i in range(100)]); y=np.array([float(d['probly'][str(i)][metric]) for i in range(100)]);z=y-x;boot=z[rng.integers(100,size=(5000,100))].mean(axis=1);print(metric,round(x.mean(),4),round(y.mean(),4),round(z.mean(),4),np.round(np.quantile(boot,[.025,.975]),4))
for i in range(16):
 h=json.load(open(f'results/matched_scenario_selection/evaluation_{i*50000}/summary.json'));print('eval uncertainty',i*50000,[(c,round(h[c]['baseline']['early_uncertainty'],5),round(h[c]['probly']['early_uncertainty'],5)) for c in h])
