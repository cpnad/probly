"""Analyze variance-selection shifts from saved logs and frozen checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agents.variance import ProblyQVarianceEstimator
from scenario_selection.selection import ROOT, DQNEnsemble, RandomizedBallCatch, candidates, paths, reset
from scenario_selection.trajectory_sampling import geometry

OUT=ROOT/'outputs/variance_shift_analysis'
RUN=ROOT/'outputs/variance_selection'
STEPS=[100000,150000,600000,650000,700000]
BATCHES=200

def measures(q):
    # q: (members, observations, actions)
    center=q.mean(axis=-1,keepdims=True)
    raw=np.var(q,axis=0,ddof=0).mean(axis=-1)
    offset=np.var(center[...,0],axis=0,ddof=0)
    relative=np.var(q-center,axis=0,ddof=0).mean(axis=-1)
    np.testing.assert_allclose(raw,offset+relative,rtol=3e-5,atol=2e-6)
    pair=np.array([np.mean((q[i]-q[j])**2,axis=-1) for i,j in [(0,1),(0,2),(1,2)]])
    return np.array([raw.mean(),offset.mean(),relative.mean(),*pair.mean(axis=1)])

def save_csv(file, rows):
    with (OUT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def load_logs(angles,edges):
    counts=np.zeros((15,3,4),int); sums=np.zeros((15,3,4)); sums2=np.zeros((15,3,4)); selected=np.zeros((15,3,4),int)
    within=np.zeros((15,3,3),float) # batches containing both high and low; high > low; high == low
    for m in range(3):
        with (RUN/'variance_selection'/f'member_{m}/selections.jsonl').open() as f:
            for line in f:
                x=json.loads(line); stage=x['key'][1]; ids=np.array([p['index'] for p in x['candidates']]); sc=np.array(x['scores']); band=np.searchsorted(edges,angles[ids],side='right')
                assert x['selected']==np.argmax(sc)
                for b in range(4):
                    y=sc[band==b];counts[stage,m,b]+=len(y);sums[stage,m,b]+=y.sum();sums2[stage,m,b]+=y@y
                selected[stage,m,band[x['selected']]]+=1
                if (band==3).any() and (band<3).any():
                    a=sc[band==3].max();b=sc[band<3].max();within[stage,m]+=(1,a>b,a==b)
    rows=[]
    for st in range(15):
      for m in range(3):
       for b in range(4):
        n=counts[st,m,b];rows.append(dict(stage=st,member=m,band=b+1,candidate_n=int(n),mean_score=sums[st,m,b]/n,selected_n=int(selected[st,m,b]),total_decisions=int(selected[st,m].sum()),paired_high_low_batches=int(within[st,m,0]),high_wins=int(within[st,m,1]),ties=int(within[st,m,2])))
    save_csv('training_log_bands.csv',rows)
    return counts,sums,selected,within

def main():
    OUT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1)
    pool=np.load(RUN/'pool.npy');angles=np.array([geometry(x)[0] for x in pool]);edges=np.quantile(angles,[.25,.5,.75]);t0=time.perf_counter()
    counts,sums,selected,within=load_logs(angles,edges)
    models=[DQNEnsemble.from_checkpoints(paths('variance_selection',s,RUN)) for s in STEPS]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for s in STEPS for p in paths('variance_selection',s,RUN)}
    specs=[candidates(pool,(91372,0,b)) for b in range(BATCHES)]
    manifest={'steps':STEPS,'batches':BATCHES,'candidate_key_prefix':[91372,0],'angle_edges':edges.tolist(),'checkpoint_sha256':hashes,'probe':'mean-Q greedy, 16 steps plus final observation','common_observations':'100000-step ensemble probe trajectories','candidate_specs':specs}
    (OUT/'config.json').write_text(json.dumps(manifest,indent=2))
    env=RandomizedBallCatch();n=BATCHES*8
    own=np.empty((len(STEPS),n,6)); fixed=np.empty_like(own); ids=np.empty(n,dtype=int); observations=[]; obs_offsets=[0]; q_own=[[] for _ in STEPS]; q_fixed=[[] for _ in STEPS]; lengths=np.zeros((len(STEPS),n),int)
    try:
        for b,batch in enumerate(specs):
            for ci,spec in enumerate(batch):
                j=b*8+ci;ids[j]=spec['index'];reference=None
                for si,model in enumerate(models):
                    obs=reset(env,spec);trace=[];obslist=[]
                    for _ in range(16):
                        obslist.append(np.array(obs,copy=True));q=model.q_values(obs).numpy();trace.append(q)
                        obs,_,term,trunc,_=env.step(int(q.mean(axis=0).argmax()))
                        if term or trunc: break
                    obslist.append(np.array(obs,copy=True));trace.append(model.q_values(obs).numpy())
                    qt=np.stack(trace,axis=1);lengths[si,j]=len(trace);own[si,j]=measures(qt);q_own[si].append(qt.transpose(1,0,2))
                    if si==0: reference=np.stack(obslist); observations.append(reference);obs_offsets.append(obs_offsets[-1]+len(reference))
                for si,model in enumerate(models):
                    q=model.q_values(reference).numpy();fixed[si,j]=measures(q);q_fixed[si].append(q.transpose(1,0,2))
                if j<10:
                    p=ProblyQVarianceEstimator().estimate(q).epistemic.numpy().mean();np.testing.assert_allclose(p,fixed[-1,j,0],rtol=1e-6)
            if (b+1)%25==0: print('batches',b+1,'/',BATCHES,flush=True)
    finally:env.close()
    # Store separate stage traces because early terminations can vary by policy.
    raw={'own':own,'fixed':fixed,'ids':ids,'angles':angles[ids],'obs100':np.concatenate(observations),'obs100_offsets':np.array(obs_offsets),'lengths':lengths}
    for si,s in enumerate(STEPS):
        raw[f'own_q_{s}']=np.concatenate(q_own[si]);raw[f'fixed_q_{s}']=np.concatenate(q_fixed[si]);raw[f'own_offsets_{s}']=np.r_[0,np.cumsum(lengths[si])]
    np.savez_compressed(OUT/'probe_data.npz',**raw)
    rows=[]
    for mode,array in [('own_policy',own),('fixed_100k_observations',fixed)]:
        for si,step in enumerate(STEPS):
            values=array[si].reshape(BATCHES,8,6);band=np.searchsorted(edges,angles[ids],side='right').reshape(BATCHES,8)
            choice=values[:,:,0].argmax(axis=1);picked=values[np.arange(BATCHES),choice];picked_band=band[np.arange(BATCHES),choice]
            for band_id in range(4):
                mask=band==band_id; x=values[mask]; rows.append(dict(mode=mode,step=step,band=band_id+1,candidates=int(mask.sum()),mean_variance=x[:,0].mean(),offset=x[:,1].mean(),action_relative=x[:,2].mean(),pair_01=x[:,3].mean(),pair_02=x[:,4].mean(),pair_12=x[:,5].mean(),selected_count=int((picked_band==band_id).sum()),selected_mean_variance=picked[picked_band==band_id,0].mean() if (picked_band==band_id).any() else np.nan))
    save_csv('matched_probe_summary.csv',rows)
    print('elapsed',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
