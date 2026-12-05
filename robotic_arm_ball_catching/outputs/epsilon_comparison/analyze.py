"""Read-only comparison of four completed matched scenario-selection runs."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenario_selection.selection import candidates
from scenario_selection.trajectory_sampling import geometry

BASE=Path('results/matched_scenario_selection'); OUT=Path('outputs/epsilon_comparison')
paths={'Random':(BASE,'baseline'),'Maximum uncertainty':(BASE,'probly'),'Fixed epsilon':(Path('outputs/epsilon_selection'),'epsilon_selection'),'Decaying epsilon':(Path('outputs/epsilon_decay_selection'),'epsilon_decay_selection')}
colors=['#0072B2','#D55E00','#009E73','#CC79A7']; markers=['o','s','^','D']; conditions=['nominal','familiar','unseen']; steps=range(0,750001,50000)
pool=np.load(BASE/'pool.npy'); angle=np.array([geometry(x)[0] for x in pool]); threshold=np.quantile(angle,.75)

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def episodes(path,group,step):
    with (path/f'evaluation_{step}'/'episodes.csv').open() as f:
        return [r for r in csv.DictReader(f) if r['group']==group]

data={}; curves=[]; final=[]; costs=[]
for label,(path,g) in paths.items():
    for m in range(3):
        d=path/g/f'member_{m}'; acc=json.loads((d/'account_750000.json').read_text()); assert acc['training']==750000 and (path==BASE or (d/'step_750000.pt').exists())
        costs.append(dict(strategy=label,member=m,**{k:acc[k] for k in ('training','probes','total','seconds','batches')}))
    for step in steps:
        source=path/f'evaluation_{step}'/'episodes.csv'
        if source.exists():
            rows=episodes(path,g,step); assert len(rows)==300
            data[label,step]={(r['condition'],int(r['scenario'])):r for r in rows}
            assert len(data[label,step])==300
        summary=json.loads((path/f'evaluation_{step}'/'summary.json').read_text())
        for cond in conditions+['overall']:
            cc=conditions if cond=='overall' else [cond]
            entry=dict(strategy=label,step=step,condition=cond,n=100*len(cc))
            entry.update({k:np.mean([summary[c][g][k] for c in cc]) for k in ('caught','reward','early_uncertainty','velocity_change','action_switch_rate')})
            curves.append(entry)
            if step==750000: final.append(entry)
for step in steps:
    ref=data['Fixed epsilon',step]
    for label in paths:
        if (label,step) not in data: continue
        assert ref.keys()==data[label,step].keys()
        for k,r in ref.items():
            assert all(r[x]==data[label,step][k][x] for x in ('seed','release','physics')), (step,label,k)
save('learning_curves.csv',curves);save('final_metrics.csv',final);save('training_costs.csv',costs)
rng=np.random.default_rng(20261205); pairs=[]
for a,b in [('Fixed epsilon','Maximum uncertainty'),('Fixed epsilon','Random'),('Decaying epsilon','Fixed epsilon'),('Decaying epsilon','Random'),('Decaying epsilon','Maximum uncertainty')]:
 for cond in conditions+['overall']:
  keys=[k for k in data[a,750000] if cond=='overall' or k[0]==cond]
  # Resample within each physics condition to preserve equal weighting.
  for metric in ('caught','reward','early_uncertainty','velocity_change','action_switch_rate'):
   blocks=[np.array([float(data[a,750000][k][metric])-float(data[b,750000][k][metric]) for k in keys if k[0]==c]) for c in conditions if any(k[0]==c for k in keys)]
   boot=np.mean([v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1) for v in blocks],axis=0)
   pairs.append(dict(contrast=f'{a} - {b}',condition=cond,metric=metric,n=len(keys),difference=np.mean([v.mean() for v in blocks]),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
save('paired_differences.csv',pairs)
# Selection keys regenerate the exact candidate pool IDs; verify the batch hash on every record.
selection=[]; stages=[]; allangles={}; allindices={}
for label,(path,g) in paths.items():
    records=[]; hashes=0
    for m in range(3):
        d=path/g/f'member_{m}'; file=d/('selections.jsonl.gz' if path==BASE else 'selections.jsonl')
        with (gzip.open(file,'rt') if file.suffix=='.gz' else file.open()) as f:
            for line in f:
                r=json.loads(line); specs=candidates(pool,r['key']); assert hashlib.sha256(json.dumps(specs).encode()).hexdigest()==r['batch_sha256']; hashes+=1
                idx=specs[r['selected']]['index']; scores=r['scores']; has=len(scores)==8
                records.append((r['key'][1],idx,angle[idx],int(angle[idx]>=threshold),int(r['decision']=='random') if 'decision' in r else (1 if label=='Random' else 0),int(scores[r['selected']]==max(scores)) if has else np.nan,r.get('scenario_epsilon',np.nan)))
    arr=np.array(records); allangles[label]=arr[:,2]; allindices[label]=arr[:,1].astype(int)
    def summary(a,stage):
        ids=a[:,1].astype(int); count=np.bincount(ids,minlength=len(pool)); p=count[count>0]/len(ids)
        return dict(strategy=label,stage=stage,n=len(ids),mean_angle_rad=a[:,2].mean(),highest_quartile_fraction=a[:,3].mean(),random_branch_fraction=a[:,4].mean(),highest_score_fraction=np.mean(a[:,5]) if np.isfinite(a[:,5]).all() else np.nan,mean_scenario_epsilon=np.mean(a[:,6]) if np.isfinite(a[:,6]).all() else np.nan,unique_ids=len(p),effective_ids=np.exp(-(p*np.log(p)).sum()))
    selection.append(summary(arr,'all'))
    stages.extend(summary(arr[arr[:,0]==i],i) for i in range(15))
    print(label,hashes,'selection records verified',flush=True)
save('selection_summary.csv',selection);save('selection_by_stage.csv',stages)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def finish(name):
    plt.tight_layout();plt.savefig(OUT/name,dpi=180);plt.close()
fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(3); width=.19
for i,label in enumerate(paths):
    y=[next(r['caught'] for r in final if r['strategy']==label and r['condition']==c)*100 for c in conditions];ax.bar(x+(i-1.5)*width,y,width,label=label,color=colors[i])
ax.set(xticks=x,xticklabels=conditions,ylabel='Catch rate (%)',ylim=(0,100),title='Final evaluation: 100 paired cases per condition');ax.legend(fontsize=8);finish('final_catch_rates.png')
for metric,title,ylabel,filename in [('caught','Learning curves','Overall catch rate (%)','learning_curves.png'),('early_uncertainty','Early epistemic uncertainty','Mean early epistemic uncertainty','epistemic_uncertainty.png')]:
 fig,ax=plt.subplots(figsize=(8,4.5))
 for i,label in enumerate(paths):
  rr=[r for r in curves if r['strategy']==label and r['condition']=='overall'];ax.plot([r['step']/1000 for r in rr],[r[metric]*(100 if metric=='caught' else 1) for r in rr],label=label,color=colors[i],marker=markers[i],markersize=3)
 ax.set(xlabel='Training transitions per member (thousands)',ylabel=ylabel,title=title);ax.grid(alpha=.2);ax.legend(fontsize=8);finish(filename)
fig,ax=plt.subplots(figsize=(8,4.5));bins=np.linspace(0,np.pi,31)
for i,label in enumerate(paths): ax.hist(allangles[label],bins=bins,density=True,histtype='step',linewidth=2,label=label,color=colors[i])
ax.axvline(threshold,color='black',linestyle='--',label='Training pool 75th percentile');ax.set(xlabel='Absolute landing angle (radians)',ylabel='Density',title='Selected trajectory angles');ax.legend(fontsize=8);finish('trajectory_angles.png')
fig,ax=plt.subplots(figsize=(8,4.5))
for i,label in enumerate(paths):
 rr=[r for r in stages if r['strategy']==label];ax.plot([r['stage']*50 for r in rr],[r['effective_ids'] for r in rr],label=label,color=colors[i],marker=markers[i],markersize=3)
ax.set(xlabel='Stage start, transitions per member (thousands)',ylabel='Effective trajectory IDs (entropy)',title='Trajectory diversity by training stage');ax.grid(alpha=.2);ax.legend(fontsize=8);finish('trajectory_diversity.png')
fig,ax=plt.subplots(figsize=(8,4.5))
for i,label in enumerate(['Fixed epsilon','Decaying epsilon']):
 rr=[r for r in stages if r['strategy']==label];ax.plot([r['stage']*50 for r in rr],[r['mean_scenario_epsilon'] for r in rr],label=label,color=colors[i+2],marker=markers[i+2],markersize=3)
ax.set(xlabel='Stage start, transitions per member (thousands)',ylabel='Mean logged scenario epsilon',ylim=(0,1.05),title='Actual scenario epsilon at decisions');ax.grid(alpha=.2);ax.legend();finish('scenario_epsilon.png')
print('Threshold radians',threshold,flush=True)
