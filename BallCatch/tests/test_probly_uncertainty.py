"""Step 1 tests for ucb_ensemble_agent/probly_uncertainty.py.

The expected values are computed by hand in plain torch, so these tests do not trust Probly either.
"""

from __future__ import annotations

import ast
import copy
import itertools
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from ucb_ensemble_agent.probly_uncertainty import make_ensemble, mean_and_sigma, member_q_values

BALLCATCH = Path(__file__).resolve().parents[1]
OWN_DIR = BALLCATCH / "ucb_ensemble_agent"
FORBIDDEN = ("probly_rl", "probly_contrib")
OBS_DIM, HIDDEN, N_ACTIONS = 30, 64, 7


def q_network() -> nn.Module:
    """The 30-64-64-7 Q-network used throughout."""
    return nn.Sequential(
        nn.Linear(OBS_DIM, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, N_ACTIONS),
    )


# --- make_ensemble ---------------------------------------------------------------------------------


def test_make_ensemble_returns_k_members_in_a_module_list() -> None:
    torch.manual_seed(0)
    members = make_ensemble(q_network(), num_members=3)
    assert isinstance(
        members, nn.ModuleList
    )  # so .parameters() / .state_dict() cover every member
    assert len(members) == 3


def test_members_have_unequal_parameters() -> None:
    torch.manual_seed(0)
    members = make_ensemble(q_network(), num_members=4)
    for a, b in itertools.combinations(range(4), 2):
        for (name, pa), pb in zip(
            members[a].named_parameters(), members[b].parameters(), strict=True
        ):
            assert not torch.equal(pa, pb), (
                f"members {a} and {b} have equal {name}: was reset_params=True used?"
            )


def test_members_share_no_tensors_with_each_other_or_with_base() -> None:
    torch.manual_seed(0)
    base = q_network()
    before = copy.deepcopy(base.state_dict())
    members = make_ensemble(base, num_members=3)
    pointers = [p.data_ptr() for p in base.parameters()] + [
        p.data_ptr() for p in members.parameters()
    ]
    assert len(pointers) == len(set(pointers)), "some parameter tensor is shared"
    for name, value in base.state_dict().items():
        assert torch.equal(value, before[name]), f"base.{name} was modified"
    for (
        member
    ) in members:  # also no member is just base itself, re-initialised in place
        for pm, pb in zip(member.parameters(), base.parameters(), strict=True):
            assert not torch.equal(pm, pb)


# --- member_q_values -------------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 5])
def test_member_q_values_shape_is_k_b_a(batch: int) -> None:
    torch.manual_seed(0)
    members = make_ensemble(q_network(), num_members=3)
    q = member_q_values(members, torch.randn(batch, OBS_DIM))
    assert q.shape == (3, batch, N_ACTIONS)
    assert q.dtype == torch.float32


def test_member_q_values_row_k_is_member_k() -> None:
    torch.manual_seed(0)
    members = make_ensemble(q_network(), num_members=3)
    obs = torch.randn(5, OBS_DIM)
    q = member_q_values(members, obs)
    for k, member in enumerate(members):
        torch.testing.assert_close(q[k], member(obs), rtol=0, atol=0)


# --- mean_and_sigma --------------------------------------------------------------------------------


def test_mean_and_sigma_match_hand_computation() -> None:
    torch.manual_seed(0)
    q = torch.randn(5, 4, N_ACTIONS) * 3  # K=5, B=4, A=7
    mu, sigma = mean_and_sigma(q)
    hand_mu = q.sum(dim=0) / q.shape[0]
    hand_sigma = (
        ((q - hand_mu) ** 2).sum(dim=0) / q.shape[0]
    ).sqrt()  # population std, ddof = 0
    assert mu.shape == sigma.shape == (4, N_ACTIONS)
    torch.testing.assert_close(mu, hand_mu, rtol=0, atol=1e-6)
    torch.testing.assert_close(sigma, hand_sigma, rtol=0, atol=1e-6)


def test_sigma_is_not_the_sample_std() -> None:
    """Guards the ddof trap: torch's default std divides by K - 1."""
    q = torch.tensor([[[0.0]], [[3.0]], [[6.0]]])
    _, sigma = mean_and_sigma(q)
    assert not torch.isclose(sigma, q.std(dim=0)).any()


def test_sigma_is_exactly_zero_for_identical_members() -> None:
    torch.manual_seed(0)
    net = q_network()
    clones = nn.ModuleList([copy.deepcopy(net) for _ in range(3)])
    q = member_q_values(clones, torch.randn(8, OBS_DIM))
    mu, sigma = mean_and_sigma(q)
    assert torch.equal(sigma, torch.zeros(8, N_ACTIONS))
    torch.testing.assert_close(mu, q[0], rtol=0, atol=1e-6)


def test_worked_example_from_the_notes() -> None:
    """B=1, A=2, K=3: members [0, 4], [3, 4], [6, 4] (worked by hand)."""
    q = torch.tensor([[[0.0, 4.0]], [[3.0, 4.0]], [[6.0, 4.0]]])
    mu, sigma = mean_and_sigma(q)
    torch.testing.assert_close(mu, torch.tensor([[3.0, 4.0]]), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        sigma, torch.tensor([[math.sqrt(6.0), 0.0]]), rtol=0, atol=1e-6
    )
    assert int(mu.argmax()) == 1  # greedy on the mean
    assert int((mu + 2.0 * sigma).argmax()) == 0  # UCB, beta = 2


# --- import guard -----------------------------------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            func = node.func
            called = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if called in ("import_module", "__import__") and isinstance(
                node.args[0].value, str
            ):
                names.add(node.args[0].value)
    return names


def test_own_package_does_not_import_the_shared_learner() -> None:
    files = sorted(OWN_DIR.rglob("*.py"))
    assert files, f"no Python files found in {OWN_DIR}"
    for path in files:
        bad = {m for m in _imported_modules(path) if m.split(".")[0] in FORBIDDEN}
        assert not bad, (
            f"{path.relative_to(OWN_DIR.parent.parent)} imports {sorted(bad)}"
        )


def test_importing_own_package_does_not_load_the_shared_learner_indirectly() -> None:
    modules = ", ".join(
        f"ucb_ensemble_agent.{p.stem}"
        for p in sorted(OWN_DIR.glob("*.py"))
        if p.stem != "__init__"
    )
    code = (
        f"import importlib, sys\nfor m in '{modules}'.split(', '): importlib.import_module(m)\n"
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=BALLCATCH
    ).stdout.strip()
    assert out == "[]", f"importing ucb_ensemble_agent loads {out}"
