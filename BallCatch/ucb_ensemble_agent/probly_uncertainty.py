"""Ensemble members and their uncertainty, built on core Probly only.

Shapes used throughout: K = number of members, B = batch of states, A = number of actions (7).
See learn/step1_probly_basics.md and learn/own_implementation_guide.md.
"""

from __future__ import annotations

import torch
from probly.method.ensemble import ensemble
from probly.quantification.decomposition.variance import (
    SecondOrderVarianceDecomposition,
)
from probly.representation.sample.torch import TorchSample

from ucb_ensemble_agent.q_networks import WithPrior

MEMBER_AXIS = 0


def make_ensemble(base: torch.nn.Module, num_members: int) -> torch.nn.ModuleList:
    """Build ``num_members`` independently initialised copies of ``base``.

    Uses core Probly's ``ensemble(base, num_members=..., reset_params=True)``: every member is a deep
    clone of ``base`` whose layers are re-initialised, so members (and their priors) start different.
    Prior networks stay frozen; this is re-asserted after cloning.

    Args:
        base: The template network, for example 30 -> 64 -> 64 -> 7. It is not modified.
        num_members: K, the number of members.

    Returns:
        A ``torch.nn.ModuleList`` of K members with different parameters and no tensors shared
        with each other or with ``base``.
    """
    if num_members < 1:
        msg = f"num_members must be >= 1, got {num_members}"
        raise ValueError(msg)
    members = ensemble(base, num_members=num_members, reset_params=True)
    for member in members:
        if isinstance(member, WithPrior):
            member.freeze_prior()
    return members


def member_q_values(members: torch.nn.ModuleList, obs: torch.Tensor) -> torch.Tensor:
    """Q-values of every member for a batch of observations.

    Args:
        members: The K members, as returned by ``make_ensemble``.
        obs: Observations, shape (B, obs_dim), float32.

    Returns:
        Tensor of shape (K, B, A), where ``result[k]`` is ``members[k](obs)``.
    """
    return torch.stack([member(obs) for member in members], dim=MEMBER_AXIS)


def mean_and_sigma(q_members: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and spread of the members' Q-values.

    sigma comes from core Probly: the members are a ``TorchSample`` with the member axis as sample
    axis, and sigma is the square root of ``SecondOrderVarianceDecomposition(...).epistemic``, which
    for point-valued members is the population variance over members (ddof = 0).

    Args:
        q_members: Tensor of shape (K, B, A), floating point.

    Returns:
        ``(mu, sigma)``, each of shape (B, A).
    """
    sample = TorchSample(q_members, sample_dim=MEMBER_AXIS)
    mu = q_members.mean(dim=MEMBER_AXIS)
    sigma = SecondOrderVarianceDecomposition(sample).epistemic.sqrt()
    return mu, sigma
