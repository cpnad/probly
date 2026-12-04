import sys,csv,json
from pathlib import Path
import numpy as np,torch

from scenario_selection.selection import paths,DQNEnsemble,RandomizedBallCatch,ProblyUncertaintyEstimator
from scenario_selection.evaluation_scenarios import scenarios
from environment.ball_catching import HOME
from dataclasses import asdict
import math

torch.set_num_threads(1); groups=['baseline','probly']; models={g:DQNEnsemble.from_checkpoints(paths({'baseline':'random_selection','probly':'uncertainty_selection'}[g],750000,Path('checkpoints'))) for g in groups};env=RandomizedBallCatch();cases=scenarios(100,17830000);rows=[];qrows=[]
for c,i,release,phys,seed in cases:
 obs,_=env.reset(seed=seed,options={'release':release,'physics':phys}); qrows.append([models[g].q_values(obs).numpy() for g in groups])
 for g in groups:
  obs,_=env.reset(seed=seed,options={'release':release,'physics':phys});actions=[];vs=[]; cmds=[];reward=0
  while True:
   action=int(models[g].q_values(obs).mean(0).argmax());actions.append(action)
   obs,r,t,u,info=env.step(action);reward+=r;vs.append(env.data.qvel[:4].copy());cmds.append(env.command.copy())
   if t or u:break
  v=np.array(vs);a=np.array(actions);cmd=np.array(cmds)
  rows.append(dict(group=g,condition=c,scenario=i,caught=int(info['caught']),length=len(a),reward=reward,velocity_change=np.linalg.norm(np.diff(v,axis=0),axis=1).mean(),mean_speed=np.linalg.norm(v,axis=1).mean(),moves=int((a!=6).sum()),move_fraction=float((a!=6).mean()),switch=float(np.mean(np.diff(a)!=0)),max_yaw=float(np.abs(cmd[:,0]).max()),command_yaw_change=float(np.abs(np.diff(np.r_[0,cmd[:,0]])).sum())))
env.close()
Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
with open('outputs/analysis/replayed_metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
q=np.array(qrows);np.save('outputs/analysis/initial_q.npy',q)
est=ProblyUncertaintyEstimator(); centered=q-q.mean(axis=-1,keepdims=True);scale=np.sqrt(np.mean(centered**2,axis=(0,2,3)));print('global centered action RMS',scale)
for j,g in enumerate(groups):
 orig=est.estimate(torch.tensor(q[:,j].transpose(1,0,2))).epistemic.numpy();norm=est.estimate(torch.tensor((q[:,j]/scale[j]).transpose(1,0,2))).epistemic.numpy();
 print('Q',g,'mean_abs',np.abs(q[:,j]).mean(),'raw mean',q[:,j].mean(),'q span',np.mean(np.ptp(q[:,j],axis=-1)),'ensemble centered spread',np.mean(np.std(centered[:,j],axis=1)),'orig epi',orig.mean(),'scaled epi',norm.mean());
 for ci,c in enumerate(['nominal','familiar','unseen']):print('qcondition',g,c,orig[ci*100:ci*100+100].mean(),norm[ci*100:ci*100+100].mean())
print('scaled q sensitivity temp: each group divided by its pooled RMS across 300 initial observations; differences also include preference geometry')
print('replay saved',len(rows))
