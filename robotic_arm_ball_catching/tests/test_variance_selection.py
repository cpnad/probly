"""Correctness checks for population Q-variance scenario selection."""

import json
from pathlib import Path

import numpy as np
import pytest

from agents.variance import ProblyQVarianceEstimator
from analysis.alternative_uncertainty import scores as offline_scores
from scenario_selection.selection import ROOT, DQNEnsemble, RandomizedBallCatch, candidates, digest, fresh, probe
from train import counts, restore, save_resume


def test_probly_variance_matches_offline_and_population_formula():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(3, 11, 7)).astype(np.float32)
    actual = ProblyQVarianceEstimator().estimate(q).epistemic.numpy()
    np.testing.assert_allclose(actual, offline_scores(q)[0][:, 1], rtol=1e-6)
    np.testing.assert_allclose(actual, q.var(axis=0, ddof=0).mean(axis=-1), rtol=1e-6)
    assert ProblyQVarianceEstimator().estimate(q[:, 0]).epistemic.ndim == 0
    with pytest.raises(ValueError):
        ProblyQVarianceEstimator().estimate([1.])


def test_probe_reproducibility_and_first_argmax():
    pool = np.load(ROOT / 'results/matched_scenario_selection/pool.npy')
    specs = candidates(pool, (0, 0, 4))
    assert specs == candidates(pool, (0, 0, 4)) and len(specs) == 8
    ensemble = DQNEnsemble([fresh(i, False).online_network for i in range(3)])
    env = RandomizedBallCatch()
    try:
        lengths, values = probe(env, ensemble, specs, ProblyQVarianceEstimator())
        repeat_lengths, repeat_values = probe(env, ensemble, specs, ProblyQVarianceEstimator())
        assert lengths == repeat_lengths and values == repeat_values
        assert all(0 <= n <= 16 for n in lengths) and np.isfinite(values).all()
        _, ties = probe(env, ensemble, [specs[0]] * 8, ProblyQVarianceEstimator())
        assert len(set(ties)) == 1 and int(np.argmax(ties)) == 0
    finally:
        env.close()


def test_resume_preserves_agent_and_scenario_position(tmp_path: Path):
    agent = fresh(0, False)
    obs = np.zeros(30, dtype=np.float32)
    agent.observe(obs, 1, 0., obs, False, False)
    stats = counts()
    stats['training'] = 1
    env = RandomizedBallCatch()
    try:
        file = tmp_path / 'resume.pt'
        save_resume(file, agent, env, None, stats, 0, 4, 97)
        restored, state = restore(file, env)
        assert digest(restored.online_network) == digest(agent.online_network)
        assert len(restored.replay_buffer) == 1
        assert state['round_id'] == 4 and state['offset'] == 97 and state['stats'] == stats
    finally:
        env.close()


def test_initial_weights_match_archived():
    expected = json.loads((ROOT / 'results/matched_scenario_selection/initial_weights.json').read_text())
    assert expected['baseline'] == expected['probly']
    assert [digest(fresh(i, False).online_network) for i in range(3)] == expected['baseline']
