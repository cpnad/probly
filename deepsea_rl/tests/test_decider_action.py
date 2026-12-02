"""Tests für den Prototyp probly_contrib.decider_action (NumPy und torch)."""

import numpy as np
import pytest
import torch
try:  # probly after 0.9.1: NumpySample in representation.sample.numpy
    from probly.representation.sample.numpy import NumpySample as ArraySample
except ImportError:  # probly 0.9.1
    from probly.representation.sample.array import ArraySample
from probly.representation.sample.torch import TorchSample

from probly_contrib.decider_action import (
    action_from_ids,
    action_from_lcb,
    action_from_mean,
    action_from_thompson,
    action_from_thompson_ucb,
    action_from_ucb,
)

# (batch=2, actions=3, K=4). Zeile 0: Aktion 0 sicher gut, Aktion 2 unsicher mit kleinerem Mittel.
# Zeile 1: alle Mitglieder einig, Aktion 1 ist die beste.
Q = np.array(
    [
        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [2.0, -0.4, 1.6, -0.4]],
        [[0.1, 0.1, 0.1, 0.1], [0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.2]],
    ],
    dtype=np.float32,
)


def samples():
    return [ArraySample(Q.copy(), sample_axis=-1), TorchSample(torch.from_numpy(Q.copy()), sample_dim=-1)]


def as_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_greedy_ucb_lcb_pick_expected_actions(sample):
    # Zeile 0: Mittel 1.0 / 0.0 / 0.7, sigma 0 / 0 / ca. 1.11
    assert as_list(action_from_mean(sample)) == [0, 1]
    assert as_list(action_from_ucb(sample, beta=1.0)) == [2, 1]  # Neugier: unsichere Aktion
    assert as_list(action_from_lcb(sample, beta=1.0)) == [0, 1]  # Vorsicht: sichere Aktion
    assert as_list(action_from_ucb(sample, beta=0.0)) == as_list(action_from_mean(sample))


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_ucb_matches_formula_with_population_std(sample):
    for beta in [0.1, 0.3, 2.0]:
        expected = (Q.mean(-1) + beta * Q.std(-1)).argmax(-1)
        assert as_list(action_from_ucb(sample, beta=beta)) == expected.tolist()


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_thompson_follows_given_member(sample):
    for k in range(Q.shape[-1]):
        assert as_list(action_from_thompson(sample, member=k)) == Q[..., k].argmax(-1).tolist()


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_thompson_with_rng_is_reproducible_and_checks_range(sample):
    a = [as_list(action_from_thompson(sample, rng=np.random.default_rng(s))) for s in range(10)]
    b = [as_list(action_from_thompson(sample, rng=np.random.default_rng(s))) for s in range(10)]
    assert a == b
    with pytest.raises(IndexError):
        action_from_thompson(sample, member=Q.shape[-1])


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_total_equals_epistemic_for_point_predictions(sample):
    assert as_list(action_from_ucb(sample, 1.0, "total")) == as_list(action_from_ucb(sample, 1.0, "epistemic"))
    with pytest.raises(ValueError, match="uncertainty"):
        action_from_ucb(sample, 1.0, "aleatoric")


def test_sample_axis_first_gives_same_result():
    first = np.moveaxis(Q, -1, 0)  # (K, batch, actions), wie QEnsemble.__call__
    assert as_list(action_from_ucb(ArraySample(first, sample_axis=0), 1.0)) == [2, 1]
    t = TorchSample(torch.from_numpy(first.copy()), sample_dim=0)
    assert action_from_ucb(t, 1.0).tolist() == [2, 1]
    assert action_from_thompson(t, member=0).tolist() == Q[..., 0].argmax(-1).tolist()


def test_torch_returns_long_tensor_on_same_device():
    out = action_from_ucb(samples()[1], 1.0)
    assert isinstance(out, torch.Tensor) and out.dtype == torch.long and out.shape == (2,)


def test_weighted_samples_are_refused():
    # probly's Varianzzerlegung ignoriert Gewichte (0.9.1 und main): sample_var 9, epistemic 25
    w_np = ArraySample(np.array([[[0.0, 10.0]]]), sample_axis=-1, weights=np.array([0.9, 0.1]))
    w_t = TorchSample(torch.tensor([[[0.0, 10.0]]]), sample_dim=-1, weights=torch.tensor([0.9, 0.1]))
    for sample in (w_np, w_t):
        for decide in (action_from_mean, action_from_ucb, action_from_lcb, action_from_thompson):
            with pytest.raises(NotImplementedError, match="weights"):
                decide(sample)


def test_unsupported_representation_raises():
    with pytest.raises(NotImplementedError):
        action_from_ucb(object())


# ---------------------------------------------------------------- IDS und Thompson + UCB
@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_ids_explores_only_when_the_information_is_worth_the_regret(sample):
    # Zeile 0: Aktion 0 sicher (Mittel 1, sigma 0), Aktion 2 unsicher (Mittel 0.7, sigma 1.11).
    # lam = 0.1: Aktion 0 hat Regret 0, also gierig. lam = 1: Aktion 2 lohnt sich (4.92 / log 4 = 3.5,
    # Aktion 0 hat Regret 0.81 ohne Informationsgewinn). Zeile 1: alle einig, Aktion 1.
    assert as_list(action_from_ids(sample, lam=0.1)) == [0, 1]
    assert as_list(action_from_ids(sample, lam=1.0)) == [2, 1]


def test_ids_does_not_depend_on_the_scale_of_the_values():
    for factor in (0.01, 1.0, 100.0):
        scaled = TorchSample(torch.from_numpy(Q * factor), sample_dim=-1)
        assert action_from_ids(scaled, lam=1.0).tolist() == [2, 1]


@pytest.mark.parametrize("sample", samples(), ids=["numpy", "torch"])
def test_thompson_ucb_adds_the_bonus_to_one_member(sample):
    # Mitglied 1, Zeile 0: Werte 1, 0, -0.4; mit beta = 2 bekommt Aktion 2 den Bonus 2.2
    assert as_list(action_from_thompson_ucb(sample, beta=0.0, member=1)) == [0, 1]
    assert as_list(action_from_thompson_ucb(sample, beta=2.0, member=1)) == [2, 1]
    assert as_list(action_from_thompson_ucb(sample, beta=0.0, member=0)) == as_list(action_from_thompson(sample, member=0))
