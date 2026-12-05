"""Exercise the established selection branches through the training runner."""
import json

import numpy as np
import pytest
import torch

from scenario_selection.selection import DQNEnsemble, ROOT, epsilon_index, fresh, scenario_epsilon_decay, uniform_index
from train import train_member


@pytest.mark.parametrize('group', ['random_selection', 'uncertainty_selection', 'epsilon_selection',
                                    'epsilon_decay_selection', 'variance_selection'])
def test_training_selection_branch(tmp_path, group):
    torch.set_num_threads(1)
    pool = np.load(ROOT / 'results/matched_scenario_selection/pool.npy')
    ensemble = DQNEnsemble([fresh(i, False).online_network for i in range(3)])
    dest = tmp_path / group / 'member_0'
    dest.mkdir(parents=True)
    train_member(tmp_path, group, 0, 0, 25, pool, ensemble)
    rows = [json.loads(line) for line in (dest / 'selections.jsonl').read_text().splitlines()]
    assert rows
    for row in rows:
        key = row['key']
        if group == 'random_selection':
            assert row['selected'] == uniform_index(key)
        elif group in ('uncertainty_selection', 'variance_selection'):
            assert row['selected'] == int(np.argmax(row['scores']))
        else:
            epsilon = row['scenario_epsilon']
            if group == 'epsilon_decay_selection':
                assert epsilon == scenario_epsilon_decay(0)
            assert row['selected'] == epsilon_index(key, row['scores'], epsilon)[0]
