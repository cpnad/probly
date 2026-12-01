"""Tests für den Blueprint probly_rl: Gymnasium direkt, eigene Netze, Adapter, eigene Regeln."""

import random

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from envs import make_env
from probly_contrib.decider_action import action_from_ucb
from probly_rl import ADAPTERS, AgentConfig, DropoutAdapter, EnsembleAdapter, UncertaintyDQN, register_adapter
from probly_rl.adapters import QEnsemble, SharedBackboneQ

TINY = AgentConfig(total_steps=200, eval_points=1, eval_episodes=1, hidden=16, mc_samples=8)


def deepsea():
    return {"env": make_env("deepsea10"), "eval_env": make_env("deepsea10")}


# ---------------------------------------------------------------- Umgebungen
def test_gymnasium_env_works_directly():
    agent = UncertaintyDQN(gym.make("CartPole-v1"), config=TINY)
    r = agent.learn()
    assert r.env == "CartPole-v1" and len(r.eval_returns) == 1 and np.isfinite(r.sigma_mean[-1])
    obs, _ = gym.make("CartPole-v1").reset(seed=0)
    assert agent.act(obs) in (0, 1)
    assert agent.act(obs, explore=True) in (0, 1)


def test_discrete_observations_are_one_hot():
    agent = UncertaintyDQN(gym.make("FrozenLake-v1"), config=TINY)
    assert agent.env.obs_dim == 16
    obs = agent.env.reset(0)
    assert obs.shape == (16,) and obs.sum() == 1.0 and obs.dtype == np.float32
    assert len(agent.learn().episode_returns) > 0


def test_unsupported_spaces_and_objects_give_clear_errors():
    with pytest.raises(TypeError, match="Observation space"):
        UncertaintyDQN(gym.make("Blackjack-v1"), config=TINY)  # Tuple-Beobachtung
    with pytest.raises(TypeError, match="Missing: name, obs_dim"):
        UncertaintyDQN(object(), config=TINY)


# ---------------------------------------------------------------- Adapter und Regeln
@pytest.mark.parametrize("uncertainty", ["ensemble", "dropout", "subensemble"])
@pytest.mark.parametrize("explore", ["eps", "ucb", "switch", "thompson"])
def test_every_adapter_with_every_rule(uncertainty, explore):
    prior = None if uncertainty == "ensemble" else 0.0
    kwargs = {**deepsea(), "uncertainty": uncertainty, "explore": explore, "config": TINY, "prior_scale": prior}
    if uncertainty == "dropout" and explore == "thompson":
        with pytest.raises(ValueError, match="Thompson"):
            UncertaintyDQN(**kwargs)
        return
    r = UncertaintyDQN(**kwargs).learn()
    assert len(r.episode_returns) == 20 and r.sigma_mean[-1] > 0


def test_dropout_sample_shape_sigma_and_deterministic_greedy():
    adapter = DropoutAdapter.build(100, 2, AgentConfig(hidden=16, dropout_p=0.3))
    s = adapter.sample(torch.rand(4, 100))
    assert s.tensor.shape == (4, 2, 30)  # mc_samples, nicht num_members
    assert s.tensor.std(-1).max() > 0  # Masken sind verschieden
    x = torch.rand(1, 100)
    assert adapter.greedy_action(x) == adapter.greedy_action(x)


def test_dropout_checks():
    with pytest.raises(ValueError, match="no dropout layer"):
        DropoutAdapter(nn.Sequential(nn.Linear(3, 2)), 5)
    with pytest.raises(ValueError, match="at least 2"):
        DropoutAdapter.build(3, 2, AgentConfig(), num_members=1)
    with pytest.raises(ValueError, match="Prior"):
        DropoutAdapter.build(3, 2, AgentConfig(), prior_scale=3.0)


def test_subensemble_trains_only_heads_and_runs_backbone_once():
    agent = UncertaintyDQN(**deepsea(), uncertainty="subensemble", config=TINY, prior_scale=0.0)
    q = agent.model.q
    assert isinstance(q, SharedBackboneQ)
    assert sum(p.numel() for p in agent.model.parameters()) == 5 * (16 * 2 + 2)  # nur die Köpfe
    calls = []
    q.members[0][0].register_forward_hook(lambda *_: calls.append(1))
    x = torch.rand(3, 100)
    fast = q(x)
    assert len(calls) == 1
    slow = torch.stack([m(x) for m in q.members])  # wie ein normales Ensemble
    assert torch.allclose(fast, slow)
    target = agent.target.q  # Kopie teilt den Rumpf weiterhin
    assert all(m[0] is target.members[0][0] for m in target.members)


def test_custom_network_module_and_function():
    net = nn.Sequential(nn.Linear(100, 8), nn.Tanh(), nn.Linear(8, 2))
    agent = UncertaintyDQN(**deepsea(), net=net, config=TINY)
    members = agent.model.q.members
    assert isinstance(members[0].net[1], nn.Tanh)
    assert not torch.equal(members[0].prior[0].weight, members[1].prior[0].weight)
    assert not torch.equal(members[0].net[0].weight, net[0].weight)  # Original bleibt unberührt

    made = []

    def factory(obs_dim, n_actions):
        made.append((obs_dim, n_actions))
        return nn.Sequential(nn.Linear(obs_dim, 8), nn.ReLU(), nn.Linear(8, n_actions))

    UncertaintyDQN(**deepsea(), net=factory, config=TINY, uncertainty="dropout", prior_scale=0.0)
    assert made == [(100, 2)]


def test_single_module_with_prior_gets_different_prior_weights():
    net = nn.Sequential(nn.Linear(100, 8), nn.ReLU(), nn.Linear(8, 2))
    agent = UncertaintyDQN(**deepsea(), net=net, num_members=1, config=TINY)
    member = agent.model.q.members[0]
    assert not torch.equal(member.net[0].weight, member.prior[0].weight)


def test_custom_explore_rule_gets_probly_sample():
    calls = []

    def lcb(sample):
        calls.append(tuple(sample.tensor.shape))
        return action_from_ucb(sample, beta=-1.0)

    UncertaintyDQN(**deepsea(), explore=lcb, config=TINY).learn()
    assert len(calls) == TINY.total_steps and calls[0] == (1, 2, 5)


def test_register_custom_adapter_in_a_few_lines():
    def tiny_ensemble(obs_dim, n_actions, cfg, net=None, num_members=None, prior_scale=None):
        q = QEnsemble(obs_dim, n_actions, num_members=3, hidden=4)
        return EnsembleAdapter(q, mask_prob=1.0)

    register_adapter("tiny", tiny_ensemble)
    try:
        agent = UncertaintyDQN(**deepsea(), uncertainty="tiny", config=TINY)
        assert agent.model.num_members == 3 and len(agent.learn().eval_returns) == 1
    finally:
        del ADAPTERS["tiny"]


def test_unknown_names_raise():
    with pytest.raises(KeyError, match="Unknown uncertainty"):
        UncertaintyDQN(**deepsea(), uncertainty="nope", config=TINY)
    with pytest.raises(ValueError, match="explore"):
        UncertaintyDQN(**deepsea(), explore="nope", config=TINY)


# ---------------------------------------------------------------- Seeds, Weitertrainieren, Speichern
def test_seed_none_does_not_reseed_global_state():
    random.seed(7)
    np.random.seed(7)  # noqa: NPY002
    py_state, np_state = random.getstate(), np.random.get_state()  # noqa: NPY002
    a = UncertaintyDQN(**deepsea(), config=TINY, seed=None)
    b = UncertaintyDQN(**deepsea(), config=TINY, seed=None)
    assert random.getstate() == py_state
    assert np.array_equal(np.random.get_state()[1], np_state[1])  # noqa: NPY002
    assert not torch.equal(a.model.q.members[0].net[0].weight, b.model.q.members[0].net[0].weight)
    assert a.learn().seed is None


def test_learn_in_parts_equals_learn_at_once():
    whole = UncertaintyDQN(**deepsea(), config=TINY, seed=3).learn()
    agent = UncertaintyDQN(**deepsea(), config=TINY, seed=3)
    agent.learn(steps=120)
    parts = agent.learn()  # Rest des Budgets
    assert parts.episode_returns == whole.episode_returns
    assert parts.eval_steps == [120, 200] and parts.total_steps == 200
    with pytest.raises(RuntimeError, match="used up"):
        agent.learn()
    agent.learn(steps=50)  # über das Budget hinaus geht ausdrücklich
    assert agent.steps_done == 250 and agent.result.eval_steps[-1] == 250


def test_save_and_load_restores_the_agent(tmp_path):
    agent = UncertaintyDQN(**deepsea(), config=TINY, explore="ucb", seed=1)
    agent.learn()
    agent.save(tmp_path / "agent.pt")
    loaded = UncertaintyDQN.load(tmp_path / "agent.pt", make_env("deepsea10"), eval_env=make_env("deepsea10"))
    assert loaded.steps_done == 200 and loaded.explore == "ucb" and loaded.cfg == agent.cfg
    obs = [make_env("deepsea10").reset(0) for _ in range(1)] + [np.eye(100, dtype=np.float32)[i] for i in range(20)]
    assert [loaded.act(o) for o in obs] == [agent.act(o) for o in obs]
    loaded.learn(steps=20)  # weitertrainieren geht


def test_load_needs_custom_parts_again(tmp_path):
    agent = UncertaintyDQN(**deepsea(), config=TINY, explore=lambda s: action_from_ucb(s, 1.0))
    agent.save(tmp_path / "agent.pt")
    with pytest.raises(ValueError, match="explore="):
        UncertaintyDQN.load(tmp_path / "agent.pt", make_env("deepsea10"))
    UncertaintyDQN.load(tmp_path / "agent.pt", make_env("deepsea10"), explore="ucb")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="kein MPS-Gerät")
def test_runs_on_mps():
    agent = UncertaintyDQN(gym.make("CartPole-v1"), config=TINY, device="mps")
    assert next(iter(agent.model.parameters())).device.type == "mps"
    assert len(agent.learn().eval_returns) == 1
