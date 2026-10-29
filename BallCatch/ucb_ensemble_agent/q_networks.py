"""Q-network and randomized prior wrapper (plain torch)."""

from __future__ import annotations

import torch
from torch import nn

OBS_DIM = 30
N_ACTIONS = 7
HIDDEN = 64
PRIOR_SCALE = 3.0


def q_network(
    obs_dim: int = OBS_DIM, hidden: int = HIDDEN, n_actions: int = N_ACTIONS
) -> nn.Sequential:
    """obs_dim -> hidden -> hidden -> n_actions, ReLU between layers, linear output (30-64-64-7)."""
    return nn.Sequential(
        nn.Linear(obs_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_actions),
    )


class WithPrior(nn.Module):
    """Q(s) = net(s) + scale * prior(s), with the prior frozen (Osband et al. 2018, randomized priors).

    The prior has the same architecture as the trainable net but its own random weights. It is never
    trained: its parameters have ``requires_grad=False`` and its forward pass runs without autograd.
    """

    def __init__(
        self, net: nn.Module, prior: nn.Module, scale: float = PRIOR_SCALE
    ) -> None:
        super().__init__()
        self.net = net
        self.prior = prior.requires_grad_(False)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Q-values, shape (B, A)."""
        with torch.no_grad():
            p = self.prior(x)
        return self.net(x) + self.scale * p

    def freeze_prior(self) -> None:
        """Set ``requires_grad=False`` on every prior parameter (again, e.g. after copying)."""
        self.prior.requires_grad_(False)
