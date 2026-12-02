"""NumPy implementations of the action deciders."""

from __future__ import annotations

import numpy as np

from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
try:  # probly after 0.9.1: NumpySample in representation.sample.numpy
    from probly.representation.sample.numpy import NumpySample as ArraySample
except ImportError:  # probly 0.9.1
    from probly.representation.sample.array import ArraySample

from ._common import (
    IDS_EPS,
    action_from_ids,
    action_from_lcb,
    action_from_mean,
    action_from_thompson,
    action_from_thompson_ucb,
    action_from_ucb,
    check_uncertainty,
    check_unweighted,
    draw_member,
)


def _mean(sample: ArraySample) -> np.ndarray:
    check_unweighted(sample)
    return np.asarray(sample.array).mean(axis=sample.sample_axis)


def _sigma(sample: ArraySample, uncertainty: str) -> np.ndarray:
    check_uncertainty(uncertainty)
    decomposition = SecondOrderVarianceDecomposition(sample)
    variance = decomposition.epistemic if uncertainty == "epistemic" else decomposition.total
    return np.sqrt(np.asarray(variance))


@action_from_mean.register(ArraySample)
def _(sample: ArraySample) -> np.ndarray:
    return np.argmax(_mean(sample), axis=-1)


@action_from_ucb.register(ArraySample)
def _(sample: ArraySample, beta: float = 1.0, uncertainty: str = "epistemic") -> np.ndarray:
    return np.argmax(_mean(sample) + beta * _sigma(sample, uncertainty), axis=-1)


@action_from_lcb.register(ArraySample)
def _(sample: ArraySample, beta: float = 1.0, uncertainty: str = "epistemic") -> np.ndarray:
    return np.argmax(_mean(sample) - beta * _sigma(sample, uncertainty), axis=-1)


@action_from_thompson.register(ArraySample)
def _(sample: ArraySample, member: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    check_unweighted(sample)
    k = draw_member(sample.sample_size, member, rng)
    return np.argmax(np.take(np.asarray(sample.array), k, axis=sample.sample_axis), axis=-1)


@action_from_ids.register(ArraySample)
def _(sample: ArraySample, lam: float = 0.1, uncertainty: str = "epistemic") -> np.ndarray:
    mean, sigma = _mean(sample), _sigma(sample, uncertainty)
    regret = (mean + lam * sigma).max(axis=-1, keepdims=True) - (mean - lam * sigma)
    gain = np.log1p(sigma**2 / ((sigma**2).mean(axis=-1, keepdims=True) + IDS_EPS)) + IDS_EPS
    return np.argmin(regret**2 / gain, axis=-1)


@action_from_thompson_ucb.register(ArraySample)
def _(
    sample: ArraySample,
    beta: float = 1.0,
    member: int | None = None,
    rng: np.random.Generator | None = None,
    uncertainty: str = "epistemic",
) -> np.ndarray:
    check_unweighted(sample)
    k = draw_member(sample.sample_size, member, rng)
    values = np.take(np.asarray(sample.array), k, axis=sample.sample_axis)
    return np.argmax(values + beta * _sigma(sample, uncertainty), axis=-1)
