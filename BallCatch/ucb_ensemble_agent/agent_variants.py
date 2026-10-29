"""The four Step 3 arms. Training-time action rules differ; evaluation is greedy on mu for all."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ucb_ensemble_agent.q_networks import PRIOR_SCALE, WithPrior, q_network
from ucb_ensemble_agent.probly_uncertainty import make_ensemble


@dataclass(frozen=True)
class Arm:
    name: str
    num_members: int
    prior_scale: float  # 0 = no prior network
    explore: str  # "eps" (epsilon-greedy on mu), "ucb" (argmax mu + 2 sigma, no eps), "greedy" (argmax mu, no eps)


ARMS = {
    "A": Arm("A", 1, 0.0, "eps"),
    "B": Arm("B", 3, PRIOR_SCALE, "eps"),
    "C": Arm("C", 3, PRIOR_SCALE, "ucb"),
    "D": Arm("D", 3, PRIOR_SCALE, "greedy"),
}


def build_members(arm: Arm, seed: int) -> nn.ModuleList:
    """Seed torch, build the base network (with a prior if the arm has one) and K Probly members."""
    torch.manual_seed(seed)
    base: nn.Module = q_network()
    if arm.prior_scale > 0:
        base = WithPrior(base, q_network(), arm.prior_scale)
    return make_ensemble(base, arm.num_members)
