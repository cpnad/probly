"""Reusable Deep Q-Network agent built from the project components."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .action_selection import epsilon_greedy_action
from .learning import dqn_update
from .network import QNetwork
from .replay_buffer import ReplayBuffer
from .target_network import TargetNetwork


@dataclass
class DQNConfig:
    """Hyperparameters for a :class:`DQNAgent`."""

    hidden_dims: tuple[int, ...] = (64, 64)
    learning_rate: float = 1e-3
    gamma: float = 0.99
    replay_capacity: int = 100_000
    batch_size: int = 64
    min_replay_size: int = 1_000
    target_sync_interval: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995


class DQNAgent:
    """Train and evaluate a DQN from flat observations and discrete actions."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        config: DQNConfig | None = None,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        """Initialize online, target, optimizer and replay components."""
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config or DQNConfig()
        self.device = torch.device(device)
        if seed is not None:
            torch.manual_seed(seed)

        self.online_network = QNetwork(obs_dim, action_dim, self.config.hidden_dims).to(
            self.device
        )
        self.target_network = TargetNetwork(
            self.online_network, self.config.target_sync_interval
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.config.learning_rate
        )
        self.replay_buffer = ReplayBuffer(self.config.replay_capacity, seed=seed)
        self.epsilon = self.config.epsilon_start
        self.learning_updates = 0
        self._action_generator = torch.Generator(device=self.device)
        if seed is not None:
            self._action_generator.manual_seed(seed)

    def select_action(self, observation: torch.Tensor | Any, training: bool = True) -> int:
        """Select an epsilon-greedy training action or a greedy inference action."""
        state = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_network(state)
        epsilon = self.epsilon if training else 0.0
        action = epsilon_greedy_action(
            q_values, epsilon, generator=self._action_generator
        )
        return int(action.squeeze().item())

    def observe(
        self,
        state: torch.Tensor | Any,
        action: int,
        reward: float,
        next_state: torch.Tensor | Any,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Store one environment transition in replay memory."""
        self.replay_buffer.add(
            torch.as_tensor(state, dtype=torch.float32),
            action,
            reward,
            torch.as_tensor(next_state, dtype=torch.float32),
            terminated,
            truncated,
        )

    def learn(self) -> float | None:
        """Run one replay update when enough transitions are available."""
        if len(self.replay_buffer) < max(
            self.config.batch_size, self.config.min_replay_size
        ):
            return None

        batch = self.replay_buffer.sample(self.config.batch_size)
        batch = type(batch)(
            states=batch.states.to(self.device),
            actions=batch.actions.to(self.device),
            rewards=batch.rewards.to(self.device),
            next_states=batch.next_states.to(self.device),
            terminated=batch.terminated.to(self.device),
            truncated=batch.truncated.to(self.device),
        )
        loss = dqn_update(
            self.online_network,
            self.target_network,
            self.optimizer,
            batch,
            self.config.gamma,
        )
        self.learning_updates += 1
        self.target_network.update(self.online_network)
        self.epsilon = max(
            self.config.epsilon_end, self.epsilon * self.config.epsilon_decay
        )
        return loss

    def save(self, path: str | Path) -> None:
        """Save model weights, optimizer state and training state."""
        checkpoint = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "config": asdict(self.config),
            "online_network": self.online_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "learning_updates": self.learning_updates,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "DQNAgent":
        """Load a saved DQN agent."""
        checkpoint: dict[str, Any] = torch.load(
            path, map_location=device, weights_only=False
        )
        config = DQNConfig(**checkpoint["config"])
        agent = cls(
            checkpoint["obs_dim"],
            checkpoint["action_dim"],
            config=config,
            device=device,
        )
        agent.online_network.load_state_dict(checkpoint["online_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.epsilon = checkpoint["epsilon"]
        agent.learning_updates = checkpoint["learning_updates"]
        agent.target_network.learning_updates = agent.learning_updates
        return agent
