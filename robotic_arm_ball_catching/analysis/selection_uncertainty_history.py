import json, pathlib, gzip, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=pathlib.Path('results/matched_scenario_selection')
out=pathlib.Path('outputs/analysis'); out.mkdir(parents=True, exist_ok=True)
rows=[[] for _ in range(15)]
for m in range(3):
 with gzip.open(root/'probly'/f'member_{m}'/'selections.jsonl.gz', 'rt') as f:
  for line in f:
   x=json.loads(line); s=np.array(x['scores']); rows[x['key'][1]].append([s.mean(),s.max(),s.max()-s.min()])
a=np.array([np.mean(x,axis=0) for x in rows]); x=np.arange(15)*50000
fig,ax=plt.subplots(figsize=(8,4.4));ax.plot(x,a[:,0],color='#1464a0',marker='o',label='Mean across 8 candidates');ax.plot(x,a[:,1],color='#803caa',marker='s',linestyle='--',label='Selected candidate (maximum)');ax.set(xlabel='Stage start: training transitions per DQN',ylabel='Mean epistemic uncertainty',title='Uncertainty-guided candidate scores during training');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'selection_uncertainty.png',dpi=180)
np.savetxt(out/'selection_uncertainty.csv',np.column_stack((x,a)),delimiter=',',header='stage_start,mean_candidate,mean_selected,mean_range',comments='')
