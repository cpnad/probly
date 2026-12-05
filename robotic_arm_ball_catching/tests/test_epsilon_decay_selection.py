"""Tests for the member transition based scenario exploration schedule."""

from __future__ import annotations

import pytest
from scenario_selection.selection import epsilon_index, scenario_epsilon_decay


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 1.0),
        (50000, 1.0),
        (100000, 0.9),
        (150000, 0.8),
        (250000, 0.6),
        (350000, 0.4),
        (425000, 0.325),
        (500000, 0.25),
        (750000, 0.25),
        (800000, 0.25),
    ],
)
def test_schedule(step, expected):
    assert scenario_epsilon_decay(step) == pytest.approx(expected)


def test_reproducibility():
    scores = list(range(8))
    for i in range(100):
        epsilon = scenario_epsilon_decay(100000 + i)
        assert epsilon_index((1, 2, i), scores, epsilon) == epsilon_index((1, 2, i), scores, epsilon)
    with pytest.raises(ValueError):
        scenario_epsilon_decay(-1)


def test_checkpoint_restores_member_schedule(tmp_path):
    import numpy as np
    from scenario_selection.selection import RandomizedBallCatch, fresh
    from train import counts, restore, save_resume

    agent = fresh(0, False)
    observation = np.zeros(30, dtype=np.float32)
    agent.observe(observation, 0, 0.0, observation, False, False)
    stats = counts()
    stats["training"] = 175000
    env = RandomizedBallCatch()
    path = tmp_path / "resume.pt"
    try:
        save_resume(path, agent, env, None, stats, 3, 7, 42)
        restored, state = restore(path, env)
        assert len(restored.replay_buffer) == 1
        assert state["round_id"] == 7 and state["offset"] == 42
        assert scenario_epsilon_decay(state["stats"]["training"]) == pytest.approx(0.75)
        key = (0, state["stage"], state["round_id"])
        assert epsilon_index(key, list(range(8)), scenario_epsilon_decay(state["stats"]["training"])) == epsilon_index(
            key, list(range(8)), 0.75
        )
    finally:
        env.close()
