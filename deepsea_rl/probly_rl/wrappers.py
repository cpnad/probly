"""Gymnasium wrappers that make more environments usable with :class:`~probly_rl.UncertaintyDQN`."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np


class DiscretizeActions(gym.ActionWrapper):
    """Turns a ``Box`` action space into a grid of fixed actions, so a DQN can choose among them.

    Every action dimension gets its own list of values; the discrete actions are all combinations.
    Example: 9 angles times 5 speeds give 45 actions::

        env = DiscretizeActions(env, [np.linspace(-1, 1, 9), np.linspace(-1, 1, 5)])

    With an integer ``n`` instead of lists, every dimension gets ``n`` evenly spaced values between its
    lower and upper bound.
    """

    def __init__(self, env: gym.Env, values: Sequence[Sequence[float]] | int) -> None:
        """Wrap ``env``; ``values`` holds the allowed values per action dimension (or a count per dimension)."""
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Box):
            msg = f"DiscretizeActions needs a Box action space, got {space}."
            raise TypeError(msg)
        low, high = np.broadcast_to(space.low, space.shape).ravel(), np.broadcast_to(space.high, space.shape).ravel()
        if isinstance(values, int):
            values = [np.linspace(lo, hi, values) for lo, hi in zip(low, high, strict=True)]
        if len(values) != low.size:
            msg = f"Expected values for {low.size} action dimensions, got {len(values)}."
            raise ValueError(msg)
        self.actions = [np.array(a, dtype=space.dtype).reshape(space.shape) for a in itertools.product(*values)]
        self.action_space = gym.spaces.Discrete(len(self.actions))

    def action(self, action: Any) -> np.ndarray:  # noqa: ANN401
        """The continuous action behind discrete index ``action``."""
        return self.actions[int(action)]
