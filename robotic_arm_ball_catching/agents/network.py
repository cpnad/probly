"""Neural network architectures for reinforcement learning."""

from collections.abc import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    """A configurable multilayer perceptron that predicts action Q-values."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (64, 64),
    ) -> None:
        """Build a Q-network for observations of size ``obs_dim``."""
        super().__init__()

        layers: list[nn.Module] = []
        input_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return raw Q-values for individual or batched observations."""
        return self.network(observations)
