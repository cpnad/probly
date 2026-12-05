"""Replay original logged probes with their frozen stage checkpoints."""
import json
import numpy as np
import torch
from agents.variance import ProblyQVarianceEstimator
from scenario_selection.selection import ROOT,DQNEnsemble,RandomizedBallCatch,paths,probe

RUN=ROOT/'outputs/variance_selection';OUT=ROOT/'outputs/variance_shift_analysis'; stages=[2,3,12,13,14]
torch.set_num_threads(1);env=RandomizedBallCatch(); result=[]
try:
 for stage in stages:
  model=DQNEnsemble.from_checkpoints(paths('variance_selection',stage*50000,RUN))
  for member in range(3):
   with (RUN/'variance_selection'/f'member_{member}/selections.jsonl').open() as f:
    record=next(x for x in map(json.loads,f) if x['key'][1]==stage)
   lengths,scores=probe(env,model,record['candidates'],ProblyQVarianceEstimator())
   assert lengths==record['lengths'];np.testing.assert_allclose(scores,record['scores'],rtol=0,atol=0)
   result.append(dict(stage=stage,member=member,key=record['key'],match=True))
finally:env.close()
(OUT/'replay_audit.json').write_text(json.dumps(result,indent=2));print('Exactly reproduced',len(result),'logged batches')
