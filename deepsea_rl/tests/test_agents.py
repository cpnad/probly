import numpy as np
import pytest
import torch

from agents import VARIANTS, AgentConfig, ReplayBuffer, backup_weight, make_config, run
from qensemble import QEnsemble


def test_sigma_from_probly_equals_std():
    q = QEnsemble(n_obs=6, n_actions=3, num_members=5, hidden=16)
    x = torch.randn(4, 6)
    q_mean, sigma = q.mean_and_sigma(x)
    raw = q(x)  # (K, B, A)
    assert torch.allclose(q_mean, raw.mean(0))
    assert torch.allclose(sigma, raw.std(0, unbiased=False), atol=1e-6)


def test_prior_is_frozen_and_different_per_member():
    q = QEnsemble(n_obs=6, n_actions=3, num_members=5, hidden=16, prior_scale=3.0)
    trainable = sum(p.numel() for p in q.parameters())
    total = sum(p.numel() for p in q.members.parameters())
    assert trainable == total // 2
    priors = [m.prior[0].weight for m in q.members]
    assert not torch.equal(priors[0], priors[1])


def test_prior_does_not_change_during_training():
    torch.manual_seed(0)
    q = QEnsemble(4, 2, 3, 8, prior_scale=3.0)
    prior_before = [m.prior[0].weight.clone() for m in q.members]
    net_before = [m.net[0].weight.clone() for m in q.members]
    opt = torch.optim.Adam(q.parameters(), lr=0.1)
    q(torch.randn(5, 4)).pow(2).sum().backward()
    opt.step()
    assert all(torch.equal(b, m.prior[0].weight) for b, m in zip(prior_before, q.members))
    assert not any(torch.equal(b, m.net[0].weight) for b, m in zip(net_before, q.members))


def test_replay_buffer_wraps_and_samples_shapes():
    buf = ReplayBuffer(capacity=5, obs_dim=3, k=4)
    for i in range(8):
        buf.add(np.full(3, i, np.float32), i % 2, 1.0, np.zeros(3, np.float32), 0.0, np.ones(4, np.float32))
    assert buf.size == 5
    s, a, r, s2, done, mask, disc = buf.sample(10, np.random.default_rng(0))
    assert s.shape == (10, 3) and a.shape == (10,) and mask.shape == (4, 10) and disc.shape == (10,)
    assert set(s[:, 0].tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}  # älteste Einträge überschrieben


def test_make_config_merges_env_defaults_and_overrides():
    cfg = make_config("lunarlander", budget="smoke", beta=5.0)
    assert cfg.total_steps == 300 and cfg.hidden == 256 and cfg.train_every == 4 and cfg.beta == 5.0
    assert isinstance(cfg, AgentConfig)


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_runs(variant):
    cfg = make_config("deepsea10", total_steps=200, eval_points=2, eval_episodes=1)
    r = run("deepsea10", variant, seed=0, cfg=cfg)
    assert r.eval_steps == [100, 200]
    assert len(r.episode_returns) == 20  # 200 Schritte / 10 pro Episode
    assert np.isnan(r.sigma_mean[-1]) == (variant == "dqn")


def test_same_seed_same_result():
    cfg = make_config("deepsea10", total_steps=300, eval_points=3, eval_episodes=1)
    a = run("deepsea10", "ens_switch_prior", 3, cfg)
    b = run("deepsea10", "ens_switch_prior", 3, cfg)
    assert a.eval_returns == b.eval_returns and a.episode_returns == b.episode_returns


def test_backup_weight_off_and_on():
    q_next = torch.tensor([[1.0, 0.0], [1.0, 4.0], [1.0, -4.0]])  # (K=3, B=2): einig / uneinig
    assert torch.equal(backup_weight(q_next, 0.0), torch.ones(2))
    w = backup_weight(q_next, 10.0)
    assert w[0] == 1.0 and 0.5 <= w[1] < 0.6  # uneinig -> fast nur noch halbes Gewicht


def test_weighted_backup_runs():
    cfg = make_config("deepsea10", total_steps=200, eval_points=1, eval_episodes=1, weighted_backup=10.0)
    assert len(run("deepsea10", "ens_switch_prior", 0, cfg).eval_returns) == 1


def test_updates_per_step_changes_training_but_not_experience():
    base = make_config("deepsea10", total_steps=200, eval_points=1, eval_episodes=1)
    more = make_config("deepsea10", total_steps=200, eval_points=1, eval_episodes=1, updates_per_step=3)
    a, b = run("deepsea10", "dqn", 0, base), run("deepsea10", "dqn", 0, more)
    assert len(a.episode_returns) == len(b.episode_returns) == 20
    assert b.config["updates_per_step"] == 3
