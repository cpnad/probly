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


def _subensemble(train_backbone, prior_scale):
    cfg = AgentConfig(total_steps=200, eval_points=1, eval_episodes=1, hidden=16, train_backbone=train_backbone)
    return UncertaintyDQN(**deepsea(), uncertainty="subensemble", config=cfg, prior_scale=prior_scale)


@pytest.mark.parametrize("prior_scale", [0.0, 3.0])
def test_subensemble_with_learning_backbone(prior_scale):
    agent = _subensemble(True, prior_scale)
    q = agent.model.q
    assert isinstance(q, SharedBackboneQ)
    backbone = (q.members[0].net if prior_scale else q.members[0])[0]
    # Rumpf (100 -> 16) einmal, dazu 5 Köpfe (16 -> 2); Prior-Netze lernen nicht mit
    assert sum(p.numel() for p in agent.model.parameters()) == 100 * 16 + 16 + 5 * (16 * 2 + 2)
    x = torch.rand(3, 100)
    slow = torch.stack([m(x) for m in q.members])  # wie ein normales Ensemble
    assert torch.allclose(q(x), slow)
    before = backbone[0].weight.detach().clone()
    agent.learn()
    assert not torch.equal(before, backbone[0].weight)  # der Rumpf hat gelernt
    target = agent.target.q  # Kopie teilt den Rumpf weiterhin
    first = target.members[0].net if prior_scale else target.members[0]
    assert all((m.net if prior_scale else m)[0] is first[0] for m in target.members)


def test_subensemble_prior_is_fixed_and_differs_per_head():
    agent = _subensemble(False, 3.0)
    members = agent.model.q.members
    priors = [m.prior for m in members]
    assert all(not p.requires_grad for prior in priors for p in prior.parameters())
    assert not torch.equal(priors[0][0].weight, priors[1][0].weight)
    before = priors[0][0].weight.clone()
    agent.learn()
    assert torch.equal(before, priors[0][0].weight)
    assert sum(p.numel() for p in agent.model.parameters()) == 5 * (16 * 2 + 2)  # Rumpf bleibt eingefroren


def test_subensemble_variant_runs_through_agents():
    from agents import make_config, run

    cfg = make_config("deepsea10", total_steps=200, eval_points=1, eval_episodes=1, hidden=16)
    r = run("deepsea10", "sub_switch_prior", 0, cfg)
    assert r.config["train_backbone"] is True and r.config["prior_scale"] == 3.0
    assert len(r.episode_returns) == 20 and r.sigma_mean[-1] > 0


def test_rainbow_variant_equals_its_settings():
    from dataclasses import replace

    from agents import make_config, run

    cfg = make_config("deepsea10", total_steps=300, eval_points=1, eval_episodes=1, hidden=16)
    r = run("deepsea10", "ens_rainbow", 0, cfg)
    manual = replace(cfg, dueling=True, per_alpha=0.6, per_sigma=0.0, directed="thompson_ucb", eps_repeat_mu=2.0)
    s = run("deepsea10", "ens_switch_prior", 0, manual)
    assert r.config["dueling"] is True and r.config["directed"] == "thompson_ucb" and r.config["per_sigma"] == 0.0
    assert r.episode_returns == s.episode_returns and r.sigma_mean == s.sigma_mean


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


# ---------------------------------------------------------------- Blick in die Zukunft: Target-Bonus, n-Schritt
def _batch(b=16, obs=100, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.rand(b, obs, generator=g),
        torch.randint(0, 2, (b,), generator=g),
        torch.rand(b, generator=g),
        torch.rand(b, obs, generator=g),
        torch.zeros(b),
        torch.ones(k, b),
        torch.full((b,), 0.99),
    )


def test_target_bonus_off_or_without_disagreement_changes_nothing():
    cfg = AgentConfig(hidden=16)
    torch.manual_seed(0)
    model = EnsembleAdapter.build(100, 2, cfg)
    batch = _batch()
    base = model.loss(batch, model, cfg)
    assert torch.equal(model.loss(batch, model, cfg, bonus=0.0), base)
    same = EnsembleAdapter.build(100, 2, cfg)  # alle Mitglieder gleich: sigma = 0, Bonus wirkungslos
    for m in same.q.members[1:]:
        m.load_state_dict(same.q.members[0].state_dict())
    assert torch.equal(same.loss(batch, same, cfg, bonus=5.0), same.loss(batch, same, cfg))


def test_target_bonus_is_clipped_and_raises_the_target():
    cfg = AgentConfig(hidden=16, target_bonus_clip=0.3)
    torch.manual_seed(0)
    model = EnsembleAdapter.build(100, 2, cfg)
    batch = _batch()
    shifted = list(batch)
    shifted[2] = batch[2] + 0.3  # riesiges kappa: Bonus überall genau an der Obergrenze
    assert torch.allclose(model.loss(batch, model, cfg, bonus=1e6), model.loss(tuple(shifted), model, cfg))
    assert model.loss(batch, model, cfg, bonus=1.0) != model.loss(batch, model, cfg)


def test_bonus_decays_linearly_to_zero():
    cfg = AgentConfig(total_steps=200, target_bonus=2.0, target_bonus_decay=0.5, hidden=16)
    agent = UncertaintyDQN(**deepsea(), config=cfg)
    values = []
    for done in (0, 50, 100, 150):
        agent.steps_done = done
        values.append(agent.bonus_now())
    assert values == [2.0, 1.0, 0.0, 0.0]


def test_target_bonus_needs_an_adapter_that_supports_it():
    cfg = AgentConfig(total_steps=200, target_bonus=1.0, hidden=16, mc_samples=8)
    with pytest.raises(ValueError, match="target_bonus"):
        UncertaintyDQN(**deepsea(), uncertainty="dropout", prior_scale=0.0, config=cfg)
    UncertaintyDQN(**deepsea(), uncertainty="subensemble", prior_scale=0.0, config=cfg)


class _Chain:
    """Vier Schritte, Belohnungen 1, 0, 2, 3, dann Ende. Beobachtung = One-Hot des Schritts."""

    name, obs_dim, n_actions, max_episode_steps = "chain", 5, 2, 4

    def reset(self, seed):
        self.t = 0
        return np.eye(5, dtype=np.float32)[0]

    def step(self, action):
        r = [1.0, 0.0, 2.0, 3.0][self.t]
        self.t += 1
        return np.eye(5, dtype=np.float32)[self.t], r, self.t == 4, False


def test_n_step_returns_and_shorter_returns_at_episode_end():
    cfg = AgentConfig(total_steps=4, n_step=3, gamma=0.9, learning_starts=10_000, eval_points=1, eval_episodes=1, hidden=8)
    agent = UncertaintyDQN(_Chain(), eval_env=_Chain(), config=cfg, num_members=2)
    agent.learn()
    buf = agent.buffer
    assert buf.size == 4
    np.testing.assert_allclose(buf.reward[:4], [1 + 0.81 * 2, 0.9 * 2 + 0.81 * 3, 2 + 0.9 * 3, 3], rtol=1e-6)
    np.testing.assert_allclose(buf.discount[:4], [0.729, 0.729, 0.81, 0.9], rtol=1e-6)
    np.testing.assert_array_equal(buf.done[:4], [0, 1, 1, 1])
    np.testing.assert_array_equal(buf.obs[:4].argmax(1), [0, 1, 2, 3])
    np.testing.assert_array_equal(buf.next_obs[:4].argmax(1), [3, 4, 4, 4])


def test_n_step_frac_switches_to_one_step_returns():
    """Nach n_step_frac des Budgets nur noch Einschritt-Returns; Wartende bekommen kürzere Returns."""
    cfg = AgentConfig(total_steps=4, n_step=3, n_step_frac=0.5, gamma=0.9, learning_starts=10_000,
                      eval_points=1, eval_episodes=1, hidden=8)
    agent = UncertaintyDQN(_Chain(), eval_env=_Chain(), config=cfg, num_members=2)
    agent.learn()
    buf = agent.buffer
    np.testing.assert_allclose(buf.reward[:4], [1 + 0.81 * 2, 0.9 * 2, 2, 3], rtol=1e-6)
    np.testing.assert_allclose(buf.discount[:4], [0.729, 0.81, 0.9, 0.9], rtol=1e-6)
    np.testing.assert_array_equal(buf.done[:4], [0, 0, 0, 1])
    np.testing.assert_array_equal(buf.next_obs[:4].argmax(1), [3, 3, 3, 4])


@pytest.mark.parametrize("uncertainty", ["ensemble", "subensemble", "dropout"])
def test_n_step_and_bonus_train_end_to_end(uncertainty):
    bonus = 0.0 if uncertainty == "dropout" else 1.0
    cfg = AgentConfig(total_steps=200, eval_points=1, eval_episodes=1, hidden=16, mc_samples=8, n_step=3, target_bonus=bonus)
    prior = None if uncertainty == "ensemble" else 0.0
    r = UncertaintyDQN(**deepsea(), uncertainty=uncertainty, prior_scale=prior, config=cfg).learn()
    assert len(r.episode_returns) == 20 and np.isfinite(r.eval_returns[-1])


# ---------------------------------------------------------------- UCB mit normiertem sigma (T25)
def _sample(values):
    """TorchSample (1, A, K) aus Werten je Aktion und Mitglied."""
    from probly.representation.sample.torch import TorchSample

    return TorchSample(torch.tensor([values], dtype=torch.float32), sample_dim=-1)


def _scaled_agent(scale, beta=1.0, clip=3.0):
    cfg = AgentConfig(total_steps=200, eval_points=1, eval_episodes=1, hidden=16, beta=beta,
                      ucb_scale=scale, ucb_scale_clip=clip)
    return UncertaintyDQN(**deepsea(), explore="ucb", config=cfg)


def test_ucb_scale_rejects_unknown_mode():
    with pytest.raises(ValueError, match="ucb_scale"):
        _scaled_agent("quatsch")


def test_scaled_ucb_sigma_and_gap():
    # Aktion 0: Mittel 1.0, sigma 0; Aktion 1: Mittel 0.5, sigma 0.5
    sample = _sample([[1.0, 1.0], [0.0, 1.0]])
    agent = _scaled_agent("sigma", beta=0.4)
    agent.sigma_running, agent.gap_running = 0.5, 0.1
    assert agent._scaled_ucb(sample) == 0  # 0.5 + 0.4 * 1 < 1.0
    agent.cfg.beta = 0.6
    assert agent._scaled_ucb(sample) == 1  # 0.5 + 0.6 * 1 > 1.0
    agent = _scaled_agent("gap", beta=4.0)
    agent.sigma_running, agent.gap_running = 0.5, 0.1
    assert agent._scaled_ucb(sample) == 0  # 0.5 + 4 * 0.1 * 1 < 1.0
    agent.gap_running = 0.2
    assert agent._scaled_ucb(sample) == 1  # 0.5 + 4 * 0.2 * 1 > 1.0


def test_scaled_ucb_clips_sigma_relative_to_its_mean():
    sample = _sample([[1.0, 1.0], [0.0, 1.0]])  # sigma der Aktion 1: 0.5
    agent = _scaled_agent("sigma", beta=0.2, clip=2.0)
    agent.sigma_running = 0.01  # sigma / Mittel = 50, begrenzt auf 2
    assert agent._scaled_ucb(sample) == 0  # 0.5 + 0.2 * 2 < 1.0


def test_running_means_start_with_the_first_state_then_follow_slowly():
    agent = _scaled_agent("gap")
    agent.cfg.ucb_scale_momentum = 0.5
    agent._update_running(_sample([[1.0, 1.0], [0.0, 1.0]]))  # sigma 0 und 0.5, Abstand 0.5
    assert agent.sigma_running == pytest.approx(0.25) and agent.gap_running == pytest.approx(0.5)
    agent._update_running(_sample([[3.0, 3.0], [0.0, 0.0]]))  # sigma 0, Abstand 3
    assert agent.sigma_running == pytest.approx(0.125) and agent.gap_running == pytest.approx(1.75)


@pytest.mark.parametrize("scale", ["sigma", "gap"])
def test_scaled_ucb_trains_and_survives_save_and_load(scale, tmp_path):
    agent = _scaled_agent(scale)
    r = agent.learn()
    assert len(r.episode_returns) == 20 and agent.sigma_running > 0 and agent.gap_running >= 0
    agent.save(tmp_path / "agent.pt")
    loaded = UncertaintyDQN.load(tmp_path / "agent.pt", make_env("deepsea10"), eval_env=make_env("deepsea10"))
    assert (loaded.sigma_running, loaded.gap_running) == (agent.sigma_running, agent.gap_running)


def test_default_ucb_keeps_no_running_means():
    agent = UncertaintyDQN(**deepsea(), explore="ucb", config=TINY)
    agent.learn()
    assert agent.sigma_running is None and agent.gap_running is None


# ---------------------------------------------------------------- Kombinationen mit anderen RL-Verfahren
def _cfg(**kw):
    return AgentConfig(total_steps=200, eval_points=1, eval_episodes=1, hidden=16, **kw)


@pytest.mark.parametrize("directed", ["ids", "thompson_ucb"])
@pytest.mark.parametrize("explore", ["ucb", "switch"])
def test_directed_rules_train(directed, explore):
    r = UncertaintyDQN(**deepsea(), explore=explore, config=_cfg(directed=directed)).learn()
    assert len(r.episode_returns) == 20 and np.isfinite(r.eval_returns[-1])


def test_directed_rule_checks():
    with pytest.raises(ValueError, match="directed"):
        UncertaintyDQN(**deepsea(), config=_cfg(directed="quatsch"))
    with pytest.raises(ValueError, match="thompson_ucb"):
        UncertaintyDQN(**deepsea(), uncertainty="dropout", prior_scale=0.0, config=_cfg(directed="thompson_ucb", mc_samples=4))


def test_eps_z_greedy_repeats_random_actions():
    cfg = _cfg(eps_repeat_mu=1.5, eps_start=1.0, eps_end=1.0)  # immer zufällig, lange Wiederholungen
    agent = UncertaintyDQN(gym.make("CartPole-v1"), explore="eps", config=cfg, num_members=1)
    obs = agent.env.reset(0)
    actions = [agent._act(obs, step=1, member=0)[0] for _ in range(300)]
    runs = 1 + sum(a != b for a, b in zip(actions, actions[1:]))
    assert runs < 100  # ohne Wiederholung wären es etwa 150 Wechsel
    with pytest.raises(ValueError, match="eps_repeat_mu"):
        UncertaintyDQN(**deepsea(), config=_cfg(eps_repeat_mu=0.5))


def test_target_pessimism_lowers_the_target():
    torch.manual_seed(0)
    agent = UncertaintyDQN(**deepsea(), config=_cfg())
    agent.learn()
    batch = tuple(t for t in agent.buffer.sample(32, np.random.default_rng(0)))
    plain = agent.model.loss(batch, agent.target, agent.cfg)
    cautious = agent.model.loss(batch, agent.target, _cfg(target_pessimism=5.0))
    assert not torch.isclose(plain, cautious)
    with pytest.raises(ValueError, match="target_pessimism"):
        UncertaintyDQN(**deepsea(), uncertainty="dropout", prior_scale=0.0, config=_cfg(target_pessimism=1.0, mc_samples=4))


def test_dueling_network_and_its_ensemble():
    from probly_rl.adapters.ensemble import DuelingHead, mlp

    net = mlp(4, 8, 3, dueling=True)
    assert isinstance(net, DuelingHead) and net(torch.rand(5, 4)).shape == (5, 3)
    agent = UncertaintyDQN(**deepsea(), config=_cfg(dueling=True))
    members = agent.model.q.members
    assert isinstance(members[0].net, DuelingHead)
    assert not torch.equal(members[0].net.value.weight, members[1].net.value.weight)  # eigene Gewichte
    assert len(agent.learn().episode_returns) == 20
    with pytest.raises(ValueError, match="noisy"):  # Dueling kann das Subensemble seit T63, NoisyNets nicht
        UncertaintyDQN(**deepsea(), uncertainty="subensemble", config=_cfg(noisy=True), prior_scale=0.0)


def test_noisy_layers_are_random_in_training_and_fixed_in_evaluation():
    from probly_rl.adapters.ensemble import NoisyLinear

    layer = NoisyLinear(4, 3)
    x = torch.rand(2, 4)
    assert not torch.equal(layer(x), layer(x))
    layer.eval()
    assert torch.equal(layer(x), layer(x))
    cfg = _cfg(noisy=True, eps_start=0.0, eps_end=0.0)
    agent = UncertaintyDQN(**deepsea(), explore="eps", config=cfg, num_members=1)
    r = agent.learn()
    assert len(r.episode_returns) == 20 and agent.model.q.members.training  # nach der Bewertung wieder an


def test_prioritized_replay_samples_by_priority_and_trains():
    from probly_rl.replay import PrioritizedReplayBuffer

    buf = PrioritizedReplayBuffer(10, 2, 1, alpha=1.0)
    for i in range(10):
        buf.add(np.zeros(2), 0, float(i), np.zeros(2), 0.0, np.ones(1))
    buf.update_priorities(np.arange(10), np.array([0.0] * 9 + [100.0]))
    batch, idx, w = buf.sample_prioritized(200, np.random.default_rng(0), beta=1.0)
    assert (idx == 9).mean() > 0.95 and w.max() == 1.0
    buf.update_priorities(np.arange(10), np.array([1.0] * 9 + [9.0]))  # Hälfte der Masse auf Index 9
    _, idx, w = buf.sample_prioritized(400, np.random.default_rng(0), beta=1.0)
    assert 0.4 < (idx == 9).mean() < 0.6
    assert w[idx == 9].max() < w[idx != 9].min()  # oft gezogene Übergänge zählen weniger
    agent = UncertaintyDQN(**deepsea(), config=_cfg(per_alpha=0.6))
    assert isinstance(agent.buffer, PrioritizedReplayBuffer)
    agent.learn()
    assert agent.buffer.max_priority > 1.0 or agent.buffer.priority[: agent.buffer.size].min() < 1.0


# ---------------------------------------------------------------- Bootstrap-Regel und Sicherheits-Fallback (T57)
def test_mean_bootstrap_equals_own_when_members_agree_and_differs_otherwise():
    torch.manual_seed(0)
    model = EnsembleAdapter.build(100, 2, AgentConfig(hidden=16))
    batch = _batch()
    own, mean = AgentConfig(hidden=16), AgentConfig(hidden=16, bootstrap_action="mean")
    assert model.loss(batch, model, own) != model.loss(batch, model, mean)
    same = EnsembleAdapter.build(100, 2, own)  # alle Mitglieder gleich: beide Regeln wählen dieselbe Aktion
    for m in same.q.members[1:]:
        m.load_state_dict(same.q.members[0].state_dict())
    assert torch.equal(same.loss(batch, same, own), same.loss(batch, same, mean))


def test_bootstrap_and_fallback_settings_are_checked():
    with pytest.raises(ValueError, match="bootstrap_action"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, bootstrap_action="max"))
    with pytest.raises(ValueError, match="fallback_rule"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, fallback_rule="sometimes"))
    with pytest.raises(ValueError, match="needs an ensemble"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10), num_members=1, fallback=lambda obs: 0)


def test_fallback_acts_and_is_counted():
    calls = []

    def controller(obs):
        calls.append(obs)
        return 1

    cfg = AgentConfig(total_steps=300, eval_points=1, eval_episodes=1, hidden=16, learning_starts=50,
                      fallback_rule="random", fallback_quantile=0.0, fallback_eval=True)
    agent = UncertaintyDQN(**deepsea(), config=cfg, fallback=controller)
    result = agent.learn()
    assert result.fallback_steps == 300 - 50 + 1  # Zufallsregel mit Quantil 0: jeder Schritt ab learning_starts
    assert result.fallback_eval_rate == [1.0]
    sig = UncertaintyDQN(make_env("cartpole"), eval_env=make_env("cartpole"),
                         config=AgentConfig(total_steps=400, eval_points=1, eval_episodes=1, hidden=16,
                                            learning_starts=50, fallback_quantile=0.9),
                         fallback=controller).learn()
    assert 0 < sig.fallback_steps < 150  # sigma-Regel: nur die unsichersten Schritte (etwa 10 %)


# ---------------------------------------------------------------- Bandit über die Stärke der Erkundung (T58)
def test_beta_arms_are_checked():
    with pytest.raises(ValueError, match="beta_arms"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, beta_arms="2"))
    with pytest.raises(ValueError, match="beta_arms"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, beta_arms="0,-1"))
    with pytest.raises(ValueError, match="ensemble"):
        UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, beta_arms="0,2"), num_members=1)


def test_bandit_tries_every_arm_then_prefers_the_better_one():
    agent = UncertaintyDQN(**deepsea(), config=AgentConfig(total_steps=10, beta_arms="0,0.5,2", bandit_c=0.1))
    assert agent.beta_now() == 0.0
    for arm in range(3):
        assert agent._choose_arm() == arm  # noqa: SLF001
        agent._arm_returns[arm].extend([1.0] if arm == 1 else [-1.0])  # noqa: SLF001
    assert agent._choose_arm() == 1  # noqa: SLF001
    agent._arm = 2  # noqa: SLF001
    assert agent.beta_now() == 2.0


def test_bandit_runs_and_records_one_choice_per_episode():
    cfg = AgentConfig(total_steps=400, eval_points=1, eval_episodes=1, hidden=16, beta_arms="0,2", switch_frac=0.1)
    result = UncertaintyDQN(**deepsea(), config=cfg).learn()
    assert len(result.bandit_choices) == len(result.episode_returns)
    assert set(result.bandit_choices) == {0, 1}


def test_subensemble_with_dueling_heads_shares_the_backbone():
    from probly_rl.adapters.subensemble import DuelingLinear

    cfg = AgentConfig(total_steps=300, eval_points=1, eval_episodes=1, hidden=16, dueling=True, train_backbone=True)
    agent = UncertaintyDQN(**deepsea(), uncertainty="subensemble", config=cfg)
    members = agent.model.q.members
    bodies = [m.net if hasattr(m, "net") else m for m in members]
    assert all(isinstance(b[1], DuelingLinear) for b in bodies)
    assert all(b[0] is bodies[0][0] for b in bodies)
    agent.learn()


# ---------------------------------------------------------------- Leicht einbauen: Wrapper, predict, Selbsttest
def test_discretize_actions_and_predict():
    from probly_rl.wrappers import DiscretizeActions

    env = DiscretizeActions(gym.make("MountainCarContinuous-v0"), [[-1.0, 0.0, 1.0]])
    assert env.action_space.n == 3 and float(env.action(2)[0]) == 1.0
    assert DiscretizeActions(gym.make("Pendulum-v1"), 4).action_space.n == 4
    with pytest.raises(TypeError, match="Box"):
        DiscretizeActions(gym.make("CartPole-v1"), 3)
    agent = UncertaintyDQN(env, config=TINY)
    obs, _ = env.reset(seed=0)
    action, state = agent.predict(obs)
    assert state is None and action == agent.act(obs) and 0 <= action < 3


def test_predict_one_hot_encodes_discrete_observations():
    agent = UncertaintyDQN(gym.make("FrozenLake-v1"), config=TINY)
    action, _ = agent.predict(0)  # Gymnasium gibt den Zustand als Zahl; der Agent kodiert ihn selbst
    assert 0 <= action < 4


# ---------------------------------------------------------------- Einstellungen automatisch wählen (T64, Stufe 1)
def test_auto_probe_tells_hard_from_easy_exploration():
    from probly_rl import auto

    assert not auto.probe(gym.make("CartPole-v1")).sparse  # konstante Belohnung je Schritt, Returns streuen
    assert auto.probe(gym.make("MountainCar-v0")).sparse  # Zufall kommt nie oben an
    assert auto.probe(make_env("deepsea10")).sparse  # nur kleine Kosten, das Ziel nie erreicht


def test_auto_config_builds_on_the_standard_and_overrides_win():
    from probly_rl import STANDARD_SETTINGS, auto

    cfg = auto.config(gym.make("CartPole-v1"), 300, eval_points=1, hidden=16)
    assert all(getattr(cfg, k) == v for k, v in STANDARD_SETTINGS.items())
    assert cfg.total_steps == 300 and cfg.hidden == 16 and cfg.eps_decay_frac == cfg.switch_frac == 0.15
    profile = auto.probe(gym.make("CartPole-v1"))
    text = auto.describe(profile, auto.choose(profile, 300))
    assert "eps_decay_frac" in text and "budget covers only" in text  # Begründungen und Hinweise stehen dabei
    UncertaintyDQN(gym.make("CartPole-v1"), config=cfg).learn()
