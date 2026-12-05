"""Checks for deterministic scenario-level exploration."""
import numpy as np
import pytest
from scenario_selection.selection import epsilon_index, uniform_index


def test_endpoints_and_reproducibility():
    scores = [1., 4., 2., 4., 0., 0., 0., 0.]
    for i in range(100):
        key = (0, 0, i)
        assert epsilon_index(key, scores, 0) == (1, False)
        assert epsilon_index(key, scores, 1) == (uniform_index(key), True)
        assert epsilon_index(key, scores, .5) == epsilon_index(key, scores, .5)


def test_frequency_and_validation():
    scores = list(range(8))
    decisions = [epsilon_index((0, 0, i), scores, .5) for i in range(10000)]
    assert .48 < np.mean([random for _, random in decisions]) < .52
    assert .54 < np.mean([index == 7 for index, _ in decisions]) < .585
    for epsilon in (-.1, 1.1, float('nan')):
        with pytest.raises(ValueError):
            epsilon_index((0, 0, 0), scores, epsilon)
    with pytest.raises(ValueError):
        epsilon_index((0, 0, 0), [float('nan')] * 8, .5)


def test_historical_evaluation_comparison(tmp_path, monkeypatch):
    import json
    import train_epsilon
    from evaluate import CONDITIONS, METRICS

    def rollouts(out, step, n):
        return [dict(condition=c, **{k: 1 for k in METRICS}) for c in CONDITIONS for _ in range(n)]

    monkeypatch.setattr(train_epsilon.evaluate, 'rollouts', rollouts)
    train_epsilon.evaluate_stage(tmp_path, 0, 100)
    result = json.loads((tmp_path / 'evaluation_0/summary.json').read_text())
    archive = json.loads((train_epsilon.ARCHIVE / 'evaluation_0/summary.json').read_text())
    for condition in CONDITIONS:
        assert result[condition]['baseline'] == archive[condition]['baseline']
        assert result[condition]['difference_vs_probly']['caught'] == 1 - archive[condition]['probly']['caught']
    assert train_epsilon.evaluate.GROUPS == ('random_selection', 'uncertainty_selection')
