"""Tests for the own implementation (ucb_ensemble_agent). Expected values are computed by hand."""

from __future__ import annotations

import ast
import copy
import itertools
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ucb_ensemble_agent import action_choice as actions
from ucb_ensemble_agent import training_loop as train_mod
from ucb_ensemble_agent.agent_variants import ARMS, build_members
from ucb_ensemble_agent.ensemble_learner import EnsembleDQN, LearnerConfig
from ucb_ensemble_agent.q_networks import WithPrior, q_network
from ucb_ensemble_agent.replay_buffer import ReplayBuffer
from ucb_ensemble_agent.probly_uncertainty import mean_and_sigma, member_q_values

BALLCATCH = Path(__file__).resolve().parents[1]
OWN_DIR = BALLCATCH / "ucb_ensemble_agent"
FORBIDDEN_ROOTS = ("probly_rl", "probly_contrib", "vendor")


# --- import guard -----------------------------------------------------------------------------------


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if called in ("import_module", "__import__", "spec_from_file_location"):
                names.add(str(node.args[0].value))
    return names


def test_guard_no_forbidden_import_statements() -> None:
    files = sorted(OWN_DIR.rglob("*.py"))
    assert len(files) >= 8, files
    for path in files:
        bad = {m for m in _imports(path) if m.split(".")[0] in FORBIDDEN_ROOTS}
        assert not bad, f"{path.name} imports {sorted(bad)}"
        assert "vendor/" not in path.read_text(), f"{path.name} refers to vendor/"


def test_guard_importing_own_package_loads_nothing_from_vendor() -> None:
    modules = [f"ucb_ensemble_agent.{p.stem}" for p in sorted(OWN_DIR.glob("*.py")) if p.stem != "__init__"]
    code = f"""
import importlib, sys
for m in {modules!r}:
    importlib.import_module(m)
names = sorted(m for m in sys.modules if m.split('.')[0] in ('probly_rl', 'probly_contrib'))
files = sorted(str(getattr(m, '__file__', '') or '') for m in list(sys.modules.values()))
print(names, [f for f in files if '/vendor/' in f], 'probly' in sys.modules)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=BALLCATCH).stdout
    assert out.strip() == "[] [] True", out  # core probly is loaded, the shared learner is not


# --- ensemble members and priors -----------------------------------------------------------------


@pytest.mark.parametrize("arm", ["B", "C", "D"])
def test_members_and_their_priors_are_independent(arm: str) -> None:
    members = build_members(ARMS[arm], seed=11)
    assert len(members) == 3
    assert all(isinstance(m, WithPrior) and m.scale == 3.0 for m in members)
    for a, b in itertools.combinations(members, 2):
        for part in ("net", "prior"):
            for pa, pb in zip(getattr(a, part).parameters(), getattr(b, part).parameters(), strict=True):
                assert not torch.equal(pa, pb), f"{part} parameters equal across members"
    for m in members:  # the prior is not a copy of the member's own net either
        assert not torch.equal(m.net[0].weight, m.prior[0].weight)
    pointers = [p.data_ptr() for p in members.parameters()]
    assert len(pointers) == len(set(pointers))


def test_priors_are_frozen_and_never_change() -> None:
    members = build_members(ARMS["C"], seed=12)
    for m in members:
        assert all(not p.requires_grad for p in m.prior.parameters())
        assert all(p.requires_grad for p in m.net.parameters())
    agent = EnsembleDQN(members)
    prior_ids = {id(p) for m in members for p in m.prior.parameters()}
    assert not prior_ids & {id(p) for p in agent.trainable}
    assert len(agent.trainable) == 3 * 6  # 3 members x (3 weights + 3 biases)
    before = copy.deepcopy(members.state_dict())
    buffer, rng = _filled_buffer(), np.random.default_rng(0)
    for _ in range(5):
        agent.update(buffer.sample(64, rng))
    after = members.state_dict()
    for name, value in before.items():
        changed = not torch.equal(value, after[name])
        assert changed == (".net." in f".{name}"), name


def test_arm_a_is_one_network_without_prior() -> None:
    members = build_members(ARMS["A"], seed=13)
    assert len(members) == 1
    assert isinstance(members[0], nn.Sequential)
    assert [tuple(p.shape) for p in members[0].parameters()] == [(64, 30), (64,), (64, 64), (64,), (7, 64), (7,)]


def test_prior_adds_scaled_prior_output() -> None:
    torch.manual_seed(0)
    net, prior = q_network(), q_network()
    wp = WithPrior(net, prior, 3.0)
    assert all(not p.requires_grad for p in wp.prior.parameters())  # frozen by WithPrior itself
    assert all(p.requires_grad for p in wp.net.parameters())
    x = torch.randn(4, 30)
    torch.testing.assert_close(wp(x), net(x) + 3.0 * prior(x), rtol=0, atol=1e-6)


# --- mu and sigma on real members -------------------------------------------------------------------


def test_mu_sigma_by_hand_on_built_members() -> None:
    members = build_members(ARMS["B"], seed=14)
    obs = torch.randn(6, 30)
    with torch.no_grad():
        q = member_q_values(members, obs)
        mu, sigma = mean_and_sigma(q)
        per = [m(obs) for m in members]
    hand_mu = (per[0] + per[1] + per[2]) / 3
    hand_sigma = (((per[0] - hand_mu) ** 2 + (per[1] - hand_mu) ** 2 + (per[2] - hand_mu) ** 2) / 3).sqrt()
    torch.testing.assert_close(mu, hand_mu, rtol=0, atol=1e-6)
    torch.testing.assert_close(sigma, hand_sigma, rtol=0, atol=1e-6)


# --- action rules ----------------------------------------------------------------------------------


def test_epsilon_schedule() -> None:
    assert actions.epsilon(0) == 1.0
    assert actions.epsilon(1000) == pytest.approx(0.99987**1000)
    crossover = math.log(0.06) / math.log(0.99987)  # about 21,640 updates
    assert actions.epsilon(int(crossover) - 1) > 0.06
    assert actions.epsilon(int(crossover) + 1) == 0.06
    assert actions.epsilon(10**7) == 0.06


def test_greedy_and_ucb_on_hand_made_tables() -> None:
    mu = torch.tensor([3.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    sigma = torch.tensor([math.sqrt(6.0), 0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    assert actions.greedy(mu) == 1
    assert actions.ucb(mu, sigma) == 0  # 3 + 2 * 2.449 = 7.90 > 4, > 1 + 4 = 5
    assert actions.ucb(mu, sigma, beta=0.0) == 1  # beta 0 is greedy
    assert actions.ucb(mu, torch.zeros(7)) == 1  # identical members: UCB = greedy
    assert actions.ucb(mu, torch.tensor([0.0, 0.0, 2.0, 0, 0, 0, 0])) == 2  # 1 + 4 = 5 > 4


def test_epsilon_greedy_limits() -> None:
    mu = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0])
    rng = np.random.default_rng(0)
    assert all(actions.epsilon_greedy(mu, 0.0, rng) == 5 for _ in range(200))
    counts = np.bincount([actions.epsilon_greedy(mu, 1.0, rng) for _ in range(7000)], minlength=7)
    assert counts.min() > 850 and counts.max() < 1150  # uniform over the 7 actions


@pytest.mark.parametrize(("arm", "expect_random"), [("A", True), ("B", True), ("C", False), ("D", False)])
def test_training_action_rule_per_arm(arm: str, expect_random: bool) -> None:
    q = torch.zeros(1 if arm == "A" else 3, 1, 7)
    q[:, 0, 4] = 1.0  # greedy = 4, members agree, so UCB = greedy too
    rng = np.random.default_rng(0)
    chosen = [train_mod.choose_action(ARMS[arm], q, updates=0, rng=rng)[0] for _ in range(300)]
    assert (set(chosen) != {4}) == expect_random  # epsilon = 1 at update 0 for eps arms


# --- learner: targets, syncs, one update by hand ---------------------------------------------------------


def _filled_buffer(n: int = 500, seed: int = 0) -> ReplayBuffer:
    rng = np.random.default_rng(seed)
    buffer = ReplayBuffer(obs_dim=30, capacity=1000)
    for i in range(n):
        buffer.add(rng.normal(size=30), i % 7, float(rng.normal()), rng.normal(size=30), i % 10 == 0)
    return buffer


def test_target_sync_exactly_every_450_updates() -> None:
    agent = EnsembleDQN(build_members(ARMS["B"], seed=15))
    buffer, rng = _filled_buffer(), np.random.default_rng(1)
    sync_points, previous = [], copy.deepcopy(agent.target.state_dict())
    for _ in range(1400):
        agent.update(buffer.sample(64, rng))
        state = agent.target.state_dict()
        if any(not torch.equal(state[k], previous[k]) for k in state):
            sync_points.append(agent.updates)
            for k in state:  # at a sync, the target equals the online members exactly
                assert torch.equal(state[k], agent.members.state_dict()[k])
            previous = copy.deepcopy(state)
    assert sync_points == [450, 900, 1350]
    assert agent.target_syncs == 3


def test_td_target_is_reward_on_terminal_transitions() -> None:
    agent = EnsembleDQN(build_members(ARMS["B"], seed=16))
    rewards = torch.tensor([1.5, -0.25, 0.0])
    y = agent.td_targets(rewards, torch.randn(3, 30) * 100, torch.ones(3))
    assert y.shape == (3, 3)
    assert torch.equal(y, rewards.expand(3, 3))


def test_each_member_bootstraps_from_its_own_target() -> None:
    agent = EnsembleDQN(build_members(ARMS["B"], seed=17))
    with torch.no_grad():  # target member k outputs the constant c_k for every action
        for k, member in enumerate(agent.target):
            last = member.net[4]
            last.weight.zero_()
            last.bias.fill_(10.0 * (k + 1))
            member.prior[4].weight.zero_()
            member.prior[4].bias.zero_()
    rewards, terminated = torch.tensor([1.0, 2.0]), torch.zeros(2)
    y = agent.td_targets(rewards, torch.randn(2, 30), terminated)
    expected = torch.stack([rewards + 0.985 * 10.0 * (k + 1) for k in range(3)])
    torch.testing.assert_close(y, expected, rtol=0, atol=1e-5)


def test_one_update_matches_hand_computed_huber_td_step() -> None:
    members = build_members(ARMS["A"], seed=18)
    agent = EnsembleDQN(members, LearnerConfig())
    net = members[0]
    target = copy.deepcopy(net)
    for p in net.parameters():  # make the target different from the online net, as after training
        with torch.no_grad():
            p.add_(0.05 * torch.randn_like(p))
    agent.target.load_state_dict(nn.ModuleList([target]).state_dict())
    batch = _filled_buffer().sample(64, np.random.default_rng(2))
    s, a, r, s2, term = batch

    # by hand: TD target, Huber loss, gradient, first Adam step
    hand = copy.deepcopy(net)
    with torch.no_grad():
        y = r + 0.985 * (1 - term) * target(s2).max(dim=1).values
    delta = hand(s).gather(1, a[:, None]).squeeze(1) - y
    huber = torch.where(delta.abs() < 1.0, 0.5 * delta**2, delta.abs() - 0.5).mean()
    grads = torch.autograd.grad(huber, list(hand.parameters()))
    lr, b1, b2, eps = 5e-4, 0.9, 0.999, 1e-8
    expected = []
    for p, g in zip(hand.parameters(), grads, strict=True):
        m_hat = (1 - b1) * g / (1 - b1)
        v_hat = (1 - b2) * g * g / (1 - b2)
        expected.append(p.detach() - lr * m_hat / (v_hat.sqrt() + eps))

    loss = agent.update(batch)
    assert loss == pytest.approx(huber.item(), rel=1e-6)
    assert agent.updates == 1
    for p, e in zip(net.parameters(), expected, strict=True):
        torch.testing.assert_close(p.detach(), e, rtol=0, atol=1e-7)
    assert F.smooth_l1_loss(torch.tensor([0.5, 3.0]), torch.zeros(2)).item() == pytest.approx((0.125 + 2.5) / 2)


# --- replay and training loop ---------------------------------------------------------------------


def test_replay_samples_uniformly_with_replacement() -> None:
    buffer = ReplayBuffer(obs_dim=30, capacity=5)
    for i in range(8):  # overwrites the oldest: holds transitions 3..7
        buffer.add(np.full(30, i, np.float32), i % 7, float(i), np.zeros(30, np.float32), False)
    assert buffer.size == 5
    s, a, r, _s2, _term = buffer.sample(1000, np.random.default_rng(0))  # batch larger than buffer: replacement
    assert s.shape == (1000, 30) and s.dtype == torch.float32 and a.dtype == torch.int64
    assert set(r.tolist()) == {3.0, 4.0, 5.0, 6.0, 7.0}
    assert torch.equal(s[:, 0], r)


class FakeEnv:
    """30-D observations; episode e lasts 3 steps; even episodes terminate, odd ones are truncated."""

    def __init__(self) -> None:
        self.resets: list[int] = []
        self.t = 0

    def reset(self, *, seed=None, options=None):
        self.resets.append(seed)
        self.t = 0
        return np.full(30, len(self.resets), np.float32), {}

    def step(self, action):
        self.t += 1
        end = self.t == 3
        odd = len(self.resets) % 2 == 0
        return np.full(30, 0.5, np.float32), 1.0, end and not odd, end and odd, {}


def test_train_loop_truncation_bootstraps_and_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = []

    class Recording(ReplayBuffer):
        def add(self, obs, action, reward, next_obs, terminated):
            stored.append(bool(terminated))
            super().add(obs, action, reward, next_obs, terminated)

    monkeypatch.setattr(train_mod, "ReplayBuffer", Recording)
    env = FakeEnv()
    calls = []
    agent, log = train_mod.train(ARMS["C"], 7, env, total_steps=900, eval_every=300, evaluate=lambda m: calls.append(len(m)) or {})
    assert stored[:6] == [False, False, True, False, False, False]  # episode 2 truncated: stored as not terminated
    assert env.resets[:4] == [700_000, 700_001, 700_002, 700_003]
    assert agent.updates == 900 - 600 + 1  # one update per transition from transition 600 on
    assert agent.target_syncs == 0
    assert calls == [3, 3, 3] and [c["step"] for c in log.curve] == [300, 600, 900]
