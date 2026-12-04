"""Target-network management for Deep Q-Networks."""

import copy

import torch
from torch import nn

from .network import QNetwork


class TargetNetwork(nn.Module):
    """Maintain a frozen, periodically synchronized copy of an online Q-network."""

    def __init__(self, online_network: QNetwork, sync_interval: int = 1_000) -> None:
        """Create an independent target copy and configure its update interval."""
        super().__init__()
        if sync_interval <= 0:
            raise ValueError("sync_interval must be positive")

        self.network = copy.deepcopy(online_network)
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.sync_interval = sync_interval
        self.learning_updates = 0

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return target-network Q-values for observations."""
        return self.network(observations)

    @torch.no_grad()
    def sync(self, online_network: QNetwork) -> None:
        """Hard-copy online-network weights into the target network."""
        self.network.load_state_dict(online_network.state_dict())

    def update(self, online_network: QNetwork) -> bool:
        """Record one learning update and sync when the interval is reached."""
        self.learning_updates += 1
        if self.learning_updates % self.sync_interval == 0:
            self.sync(online_network)
            return True
        return False
