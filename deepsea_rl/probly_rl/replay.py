"""Replay buffer with one bootstrap mask and one discount factor per transition."""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Ring buffer of transitions. ``mask`` has one entry per ensemble member (1 for single models).

    ``discount`` is the factor in front of the bootstrapped value: gamma for one-step transitions,
    gamma**m for an m-step return (shorter at the end of an episode).
    """

    def __init__(self, capacity: int, obs_dim: int, k: int) -> None:
        """Allocate ``capacity`` transitions with observations of size ``obs_dim`` and masks of size ``k``."""
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)  # true termination only, not time limits
        self.mask = np.zeros((capacity, k), np.float32)
        self.discount = np.ones(capacity, np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(
        self,
        o: np.ndarray,
        a: int,
        r: float,
        o2: np.ndarray,
        done: float,
        mask: np.ndarray,
        discount: float = 1.0,
    ) -> None:
        """Store one transition, overwriting the oldest once the buffer is full."""
        i = self.pos
        self.obs[i], self.action[i], self.reward[i] = o, a, r
        self.next_obs[i], self.done[i], self.mask[i], self.discount[i] = o2, done, mask, discount
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        """Return (obs, action, reward, next_obs, done, mask, discount); mask has shape (K, n)."""
        idx = rng.integers(0, self.size, n)
        t = torch.from_numpy
        return (
            t(self.obs[idx]),
            t(self.action[idx]),
            t(self.reward[idx]),
            t(self.next_obs[idx]),
            t(self.done[idx]),
            t(self.mask[idx]).T,
            t(self.discount[idx]),
        )
