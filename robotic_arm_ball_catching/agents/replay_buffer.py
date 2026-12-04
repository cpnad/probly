"""Environment-independent experience replay for reinforcement learning."""

import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Transition:
    """A single environment transition stored by the replay buffer."""

    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class TransitionBatch:
    """A sampled batch of transitions represented as PyTorch tensors."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class ReplayBuffer:
    """A fixed-capacity replay buffer with reproducible random sampling."""

    def __init__(self, capacity: int = 100_000, seed: int | None = None) -> None:
        """Create a replay buffer with an optional sampling seed."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.capacity = capacity
        self._transitions: list[Transition] = []
        self._random = random.Random(seed)

    def add(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Add a transition, evicting the oldest one at capacity."""
        transition = Transition(
            state=state.detach().clone(),
            action=action,
            reward=reward,
            next_state=next_state.detach().clone(),
            terminated=terminated,
            truncated=truncated,
        )
        if len(self._transitions) == self.capacity:
            self._transitions.pop(0)
        self._transitions.append(transition)

    def sample(self, batch_size: int) -> TransitionBatch:
        """Sample distinct transitions and collate them into batched tensors."""
        if not 0 < batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and the buffer length")

        transitions = [
            self._transitions[index]
            for index in self._random.sample(range(len(self)), batch_size)
        ]
        device = transitions[0].state.device
        return TransitionBatch(
            states=torch.stack([item.state for item in transitions]),
            actions=torch.tensor(
                [item.action for item in transitions], dtype=torch.long, device=device
            ),
            rewards=torch.tensor(
                [item.reward for item in transitions], dtype=torch.float32, device=device
            ),
            next_states=torch.stack([item.next_state for item in transitions]),
            terminated=torch.tensor(
                [item.terminated for item in transitions], dtype=torch.bool, device=device
            ),
            truncated=torch.tensor(
                [item.truncated for item in transitions], dtype=torch.bool, device=device
            ),
        )

    def __len__(self) -> int:
        """Return the number of stored transitions."""
        return len(self._transitions)
