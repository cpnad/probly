import numpy as np
import pytest
import torch

from deepsea_agents import VARIANTS, Config, QEnsemble, epsilon, train, uses_ucb

SMALL = Config(size=5, episodes=30, eval_every=10)


def test_ensemble_shape_is_k_b_a():
    q = QEnsemble(n_obs=25, n_actions=2, num_members=5, hidden=16)
    assert q(torch.zeros(7, 25)).shape == (5, 7, 2)


def test_members_start_different_and_target_is_exact_copy():
    q = QEnsemble(n_obs=25, n_actions=2, num_members=5, hidden=16)
    out = q(torch.randn(3, 25))
    assert out.std(dim=0).mean() > 0
    target = q.copy()
    assert torch.equal(target(torch.ones(2, 25)), q(torch.ones(2, 25)))
    assert target.members[0][0].weight.data_ptr() != q.members[0][0].weight.data_ptr()


def test_switch_schedule():
    cfg = Config(switch_episode=300)
    assert not uses_ucb("ens_switch", cfg, 299)
    assert uses_ucb("ens_switch", cfg, 300)
    assert uses_ucb("ens_ucb", cfg, 0)
    assert not uses_ucb("ens_eps", cfg, 10_000)
    assert epsilon(cfg, 0) == 1.0 and epsilon(cfg, 10_000) == pytest.approx(0.1)


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_runs(variant):
    r = train(variant, seed=0, cfg=SMALL)
    assert r.visits.sum() == SMALL.size * SMALL.episodes
    assert r.eval_episodes == [10, 20, 30]
    assert np.isnan(r.sigma).all() == (variant == "dqn_eps")


def test_same_seed_same_result():
    a = train("ens_ucb", seed=1, cfg=SMALL)
    b = train("ens_ucb", seed=1, cfg=SMALL)
    assert a.eval_returns == b.eval_returns
    assert np.array_equal(a.visits, b.visits)
