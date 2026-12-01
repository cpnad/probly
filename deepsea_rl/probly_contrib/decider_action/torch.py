"""Torch implementations of the action deciders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representation.sample.torch import TorchSample

from ._common import (
    action_from_lcb,
    action_from_mean,
    action_from_thompson,
    action_from_ucb,
    check_uncertainty,
    check_unweighted,
    draw_member,
)

if TYPE_CHECKING:
    import numpy as np


def _mean(sample: TorchSample) -> torch.Tensor:
    check_unweighted(sample)
    return sample.tensor.mean(dim=sample.sample_dim)


def _sigma(sample: TorchSample, uncertainty: str) -> torch.Tensor:
    check_uncertainty(uncertainty)
    decomposition = SecondOrderVarianceDecomposition(sample)
    variance = decomposition.epistemic if uncertainty == "epistemic" else decomposition.total
    return torch.sqrt(variance)


@action_from_mean.register(TorchSample)
def _(sample: TorchSample) -> torch.Tensor:
    return torch.argmax(_mean(sample), dim=-1)


@action_from_ucb.register(TorchSample)
def _(sample: TorchSample, beta: float = 1.0, uncertainty: str = "epistemic") -> torch.Tensor:
    return torch.argmax(_mean(sample) + beta * _sigma(sample, uncertainty), dim=-1)


@action_from_lcb.register(TorchSample)
def _(sample: TorchSample, beta: float = 1.0, uncertainty: str = "epistemic") -> torch.Tensor:
    return torch.argmax(_mean(sample) - beta * _sigma(sample, uncertainty), dim=-1)


@action_from_thompson.register(TorchSample)
def _(sample: TorchSample, member: int | None = None, rng: np.random.Generator | None = None) -> torch.Tensor:
    check_unweighted(sample)
    k = draw_member(sample.sample_size, member, rng)
    return torch.argmax(sample.tensor.select(sample.sample_dim, k), dim=-1)
