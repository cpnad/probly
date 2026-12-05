"""Verify recorded protocol and completed variance checkpoints, read-only."""
import json
from pathlib import Path
import numpy as np
import torch
from scenario_selection.selection import digest, DQNEnsemble

base=Path('results/matched_scenario_selection'); variance=Path('outputs/variance_selection')
reference=json.loads((base/'config.json').read_text()); current=json.loads((variance/'config.json').read_text())
keys=['stages','stage_size','members','init_seeds','schedule_seed','pool_seed','pool_size','dqn','horizon','candidates','evaluation_seed','evaluation_n']
for key in keys: assert current[key]==reference[key], key
assert current['scenario_epsilon']==0 and current['tie_break']=='first_argmax'
arch=json.loads((base/'initial_weights.json').read_text()); initial=json.loads((variance/'initial_weights.json').read_text())['variance_selection']; assert initial==arch['baseline']==arch['probly']
np.testing.assert_array_equal(np.load(variance/'pool.npy'),np.load(base/'pool.npy'))
result={'matched_config_fields':keys,'initial_hashes':initial,'members':[],'limitations':'Runtime environment versions and frozen-refresh behavior are not independently recorded in checkpoint metadata; code and completed stage files support the declared protocol.'}
for member in range(3):
 d=variance/'variance_selection'/f'member_{member}'
 a=json.loads((d/'account_750000.json').read_text()); assert a['training']==750000 and a['updates']==749401 and a['total']==a['training']+a['probes']
 for step in range(0,750001,50000):
  p=d/f'step_{step}.pt'; assert p.exists(); checkpoint=torch.load(p,map_location='cpu',weights_only=True)
  assert checkpoint['learning_updates']==max(0,step-599)
  assert json.loads((d/f'account_{step}.json').read_text())['training']==step
 start=DQNEnsemble.from_checkpoints([d/'step_0.pt']); assert digest(start.members[0])==initial[member]
 result['members'].append({'member':member,**{k:a[k] for k in ('training','updates','probes','total','batches','seconds','variance_probe_seconds')}})
(variance.parent/'five_strategy_comparison'/'protocol_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
