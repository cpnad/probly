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


class PrioritizedReplayBuffer(ReplayBuffer):
    """Replay with sampling probability proportional to priority**alpha (Schaul et al., 2016).

    New transitions get the largest priority seen so far, so every transition is replayed at least
    once with high probability. Sampling is O(capacity) per batch, fine for the buffer sizes here.
    """

    def __init__(self, capacity: int, obs_dim: int, k: int, alpha: float = 0.6) -> None:
        """Like :class:`ReplayBuffer`, plus one priority per transition."""
        super().__init__(capacity, obs_dim, k)
        self.alpha = alpha
        self.priority = np.zeros(capacity, np.float64)
        self.max_priority = 1.0

    def add(self, *args: object, **kwargs: object) -> None:
        """Store one transition with the largest priority so far."""
        i = self.pos
        super().add(*args, **kwargs)  # type: ignore[arg-type]
        self.priority[i] = self.max_priority

    def sample_prioritized(
        self, n: int, rng: np.random.Generator, beta: float
    ) -> tuple[tuple[torch.Tensor, ...], np.ndarray, torch.Tensor]:
        """Batch as in :meth:`sample`, the drawn indices and normalized importance weights (n,)."""
        p = self.priority[: self.size] ** self.alpha
        probs = p / p.sum()
        idx = rng.choice(self.size, n, p=probs)
        w = (self.size * probs[idx]) ** (-beta)
        w = w / w.max()
        t = torch.from_numpy
        batch = (
            t(self.obs[idx]),
            t(self.action[idx]),
            t(self.reward[idx]),
            t(self.next_obs[idx]),
            t(self.done[idx]),
            t(self.mask[idx]).T,
            t(self.discount[idx]),
        )
        return batch, idx, torch.from_numpy(w.astype(np.float32))

    def update_priorities(self, idx: np.ndarray, priority: np.ndarray) -> None:
        """New priorities for the transitions at ``idx`` (a small floor keeps every transition possible)."""
        priority = np.asarray(priority, np.float64) + 1e-6
        self.priority[idx] = priority
        self.max_priority = max(self.max_priority, float(priority.max()))
