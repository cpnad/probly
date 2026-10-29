"""Action rules on the ensemble's mean mu and spread sigma, each of shape (A,) for one state."""

from __future__ import annotations

import numpy as np
import torch

EPS_END = 0.06
EPS_DECAY_PER_UPDATE = 0.99987
UCB_BETA = 2.0


def epsilon(updates: int) -> float:
    """Exploration rate after ``updates`` gradient updates: max(0.06, 0.99987 ** updates)."""
    return max(EPS_END, EPS_DECAY_PER_UPDATE**updates)


def greedy(mu: torch.Tensor) -> int:
    """argmax of the mean Q (ties: lowest index, as torch.argmax)."""
    return int(torch.argmax(mu))


def epsilon_greedy(mu: torch.Tensor, eps: float, rng: np.random.Generator) -> int:
    """With probability ``eps`` a uniformly random action, otherwise greedy on the mean Q."""
    if rng.random() < eps:
        return int(rng.integers(mu.shape[-1]))
    return greedy(mu)


def ucb(mu: torch.Tensor, sigma: torch.Tensor, beta: float = UCB_BETA) -> int:
    """argmax(mu + beta * sigma); no epsilon."""
    return int(torch.argmax(mu + beta * sigma))
