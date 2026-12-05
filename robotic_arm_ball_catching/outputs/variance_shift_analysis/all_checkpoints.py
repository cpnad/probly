"""Evaluate every saved checkpoint on the existing fixed 100k probe observations."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scenario_selection.selection import ROOT,DQNEnsemble,paths

OUT=ROOT/'outputs/variance_shift_analysis'; RUN=ROOT/'outputs/variance_selection'; x=np.load(OUT/'probe_data.npz');obs=x['obs100']; offsets=x['obs100_offsets']; counts=np.diff(offsets); angles=x['angles']; edges=json.loads((OUT/'config.json').read_text())['angle_edges']; band=np.searchsorted(edges,angles,side='right'); torch.set_num_threads(1)
rows=[];hashes={}; all_q={}
for step in range(0,750001,50000):
 pp=paths('variance_selection',step,RUN); model=DQNEnsemble.from_checkpoints(pp)
 for p in pp:hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 q=model.q_values(obs).numpy();assert q.shape==(3,len(obs),7);mean=q.mean(axis=-1);center=q-mean[...,None];total=q.var(axis=0).mean(axis=-1); offset=mean.var(axis=0);relative=center.var(axis=0).mean(axis=-1)
 np.testing.assert_allclose(total,offset+relative,rtol=3e-5,atol=2e-6)
 score=np.add.reduceat(total,offsets[:-1])/counts;off=np.add.reduceat(offset,offsets[:-1])/counts;rel=np.add.reduceat(relative,offsets[:-1])/counts
 selected=score.reshape(-1,8).argmax(axis=1);selected_rel=rel.reshape(-1,8).argmax(axis=1);selected_off=off.reshape(-1,8).argmax(axis=1);b=band.reshape(-1,8); index=np.arange(len(b))
 rows.append(dict(step=step,mean_q_0=float(mean[0].mean()),mean_q_1=float(mean[1].mean()),mean_q_2=float(mean[2].mean()),mean_variance=float(total.mean()),offset_variance=float(offset.mean()),relative_variance=float(relative.mean()), high_selection=float((b[index,selected]==3).mean()),high_selection_offset=float((b[index,selected_off]==3).mean()),high_selection_centered=float((b[index,selected_rel]==3).mean()), offset_choice_agreement=float((selected==selected_off).mean()),centered_choice_agreement=float((selected==selected_rel).mean())))
 all_q[f'q_{step}']=q.transpose(1,0,2)
with (OUT/'all_checkpoint_fixed_observations.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/'all_checkpoint_hashes.json').write_text(json.dumps(hashes,indent=2));np.savez_compressed(OUT/'all_checkpoint_fixed_q.npz',**all_q)
print('Completed',len(rows),'checkpoints on',len(obs),'identical observations')
