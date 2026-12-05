"""Exercise interruption and continuation of member-specific selection state."""
import json

import numpy as np
import pytest
import torch

import train
from scenario_selection.selection import DQNEnsemble, ROOT, fresh


def test_interrupted_training_matches_uninterrupted(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    pool = np.load(ROOT / 'results/matched_scenario_selection/pool.npy')
    ensemble = DQNEnsemble([fresh(i, False).online_network for i in range(3)])
    original_save = train.save_resume
    logs = []
    for name in ('continuous', 'interrupted'):
        out = tmp_path / name
        dest = out / 'diversity_selection/member_0'
        dest.mkdir(parents=True)
        monkeypatch.setattr(train, 'PILOT', out)
        if name == 'interrupted':
            def stop_after_checkpoint(*args):
                original_save(*args)
                raise RuntimeError('simulated interruption')
            monkeypatch.setattr(train, 'save_resume', stop_after_checkpoint)
            with pytest.raises(RuntimeError, match='simulated interruption'):
                train.train_member(out, 'diversity_selection', 0, 0, 370, pool, ensemble)
            monkeypatch.setattr(train, 'save_resume', original_save)
        train.train_member(out, 'diversity_selection', 0, 0, 370, pool, ensemble)
        train.train_member(out, 'diversity_selection', 0, 1, 370, pool, ensemble)
        rows = [json.loads(line) for line in (dest / 'selections.jsonl').read_text().splitlines()]
        state = json.loads((dest / 'progress.json').read_text())
        checkpoint = torch.load(dest / 'step_740.pt', weights_only=True)
        weights = {k: v.clone() for k, v in checkpoint['online_network'].items()}
        logs.append((rows, state['quartile_counts'], state['quartile_counts_by_stage'], weights))
        cumulative = [0, 0, 0, 0]
        for row in rows:
            assert row['quartile_counts_before'] == cumulative
            cumulative[row['selected_quartile']] += 1
        assert cumulative == state['quartile_counts']
    assert logs[0][:3] == logs[1][:3]
    for key in logs[0][3]:
        assert torch.equal(logs[0][3][key], logs[1][3][key])
