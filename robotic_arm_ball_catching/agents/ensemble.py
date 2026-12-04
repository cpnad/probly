"""Environment-independent inference with an ensemble of DQN members."""

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from .action_selection import greedy_action
from .dqn import DQNAgent


class DQNEnsemble:
    """Collect and aggregate Q-values from independently trained DQNs."""

    def __init__(self, members: Sequence[nn.Module]) -> None:
        """Create an ensemble from independent Q-value-producing modules."""
        if not members:
            raise ValueError("at least one ensemble member is required")

        self.members = tuple(members)
        for member in self.members:
            member.eval()
            for parameter in member.parameters():
                parameter.requires_grad_(False)

    @classmethod
    def from_checkpoints(
        cls,
        paths: Sequence[str | Path],
        *,
        device: str | torch.device = "cpu",
    ) -> "DQNEnsemble":
        """Load online networks from saved :class:`DQNAgent` checkpoints."""
        if not paths:
            raise ValueError("at least one checkpoint is required")
        agents = [DQNAgent.load(path, device=device) for path in paths]
        return cls([agent.online_network for agent in agents])

    @property
    def ensemble_size(self) -> int:
        """Return the number of DQN members."""
        return len(self.members)

    def q_values(self, observations: torch.Tensor | Any) -> torch.Tensor:
        """Return member Q-values with leading ensemble dimension."""
        first_parameter = next(self.members[0].parameters(), None)
        device = first_parameter.device if first_parameter is not None else "cpu"
        tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
        with torch.no_grad():
            return torch.stack([member(tensor) for member in self.members])

    def mean_q_values(self, observations: torch.Tensor | Any) -> torch.Tensor:
        """Return mean Q-values across ensemble members."""
        return self.q_values(observations).mean(dim=0)

    def std_q_values(self, observations: torch.Tensor | Any) -> torch.Tensor:
        """Return population standard deviation of Q-values across members."""
        return self.q_values(observations).std(dim=0, unbiased=False)

    def select_action(self, observations: torch.Tensor | Any) -> torch.Tensor:
        """Select greedy action(s) using the ensemble mean Q-values."""
        return greedy_action(self.mean_q_values(observations))
