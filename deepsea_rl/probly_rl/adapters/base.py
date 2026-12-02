"""The interface between the agent and a probly uncertainty method.

probly turns a network into an uncertainty-aware model with one call, but different methods
are trained differently: an ensemble needs one loss per member, bootstrap masks and its own
targets, an MC-dropout network is trained like a normal network and only sampled at
prediction time. An adapter answers exactly the questions the agent needs:

1. how to build the model from a network (usually the probly call),
2. how to get a probly sample of Q-values for a batch of states,
3. how to compute the loss on a replay batch.

Everything else (replay, targets, exploration, evaluation) lives in the agent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    import torch

    from probly.representation.sample.torch import TorchSample
    from probly_rl.config import AgentConfig

    Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class UncertaintyAdapter(ABC):
    """Base class for adapters. Subclass it to plug in another probly method."""

    #: Number of samples K in :meth:`sample`; also the range of Thompson members.
    num_members: int = 1

    #: True if member k is the same hypothesis on every call (needed for Thompson sampling, which
    #: follows one member for a whole episode). False for methods that draw fresh samples, like
    #: MC dropout.
    consistent_members: bool = True

    #: True if :meth:`loss` can add the optimistic target bonus kappa * sigma(s, a).
    supports_target_bonus: bool = False

    @abstractmethod
    def parameters(self) -> list[torch.nn.Parameter]:
        """Trainable parameters, passed to the optimizer."""

    @abstractmethod
    def sample(self, x: torch.Tensor) -> TorchSample:
        """Q-values for states x (B, obs_dim) as a probly TorchSample with tensor (B, A, K)."""

    @abstractmethod
    def greedy_action(self, x: torch.Tensor) -> int:
        """Deterministic best action for a single state x (1, obs_dim), used for evaluation."""

    @abstractmethod
    def loss(self, batch: Batch, target: Self, cfg: AgentConfig, bonus: float = 0.0) -> torch.Tensor:
        """Scalar loss on a replay batch (obs, action, reward, next_obs, done, mask, discount).

        ``discount`` is gamma**m for an m-step return. ``bonus`` is the current kappa of the
        optimistic target; adapters with ``supports_target_bonus = False`` receive 0.
        """

    @abstractmethod
    def copy(self) -> Self:
        """Independent copy, used as target network."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """All weights, for saving and for target updates."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load weights from :meth:`state_dict`."""

    @abstractmethod
    def to(self, device: torch.device | str) -> Self:
        """Move the model to ``device`` and return self."""

    def train(self, mode: bool = True) -> None:  # noqa: B027  (optional hook, default: nothing to switch)
        """Training mode on or off; the agent turns it off for greedy evaluation."""

    def load_from(self, other: Self) -> None:
        """Copy the weights of ``other`` into this adapter (target update)."""
        self.load_state_dict(other.state_dict())

    @property
    def mask_dim(self) -> int:
        """Length of the bootstrap mask stored per transition."""
        return 1

    def make_mask(self, rng: np.random.Generator) -> np.ndarray:  # noqa: ARG002
        """Bootstrap mask for a new transition. Single models learn from every transition."""
        return np.ones(self.mask_dim, np.float32)
