"""The small environment interface the agent uses, plus a wrapper for Gymnasium."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

ENV_ATTRIBUTES = ("name", "obs_dim", "n_actions", "max_episode_steps", "reset", "step")


@runtime_checkable
class Env(Protocol):
    """Flat float32 observations, discrete actions, separate terminated/truncated flags."""

    name: str
    obs_dim: int
    n_actions: int
    max_episode_steps: int

    def reset(self, seed: int) -> np.ndarray:
        """Start an episode and return the first observation, shape (obs_dim,)."""
        ...

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        """Return (observation, reward, terminated, truncated)."""
        ...


class GymnasiumEnv:
    """Wraps an existing Gymnasium environment with a discrete action space.

    Box observations are flattened. Discrete observations (e.g. FrozenLake, Taxi) are one-hot
    encoded, because a state index fed in as a single number is very hard to learn from.
    """

    def __init__(self, env: Any, max_episode_steps: int | None = None) -> None:  # noqa: ANN401
        """Wrap ``env``; ``max_episode_steps`` overrides the limit from the env spec."""
        from gymnasium import spaces  # noqa: PLC0415

        if not isinstance(env.action_space, spaces.Discrete):
            msg = f"Only discrete action spaces are supported, got {env.action_space}."
            raise TypeError(msg)
        space = env.observation_space
        if isinstance(space, spaces.Discrete):
            self._one_hot: int | None = int(space.n)
            self.obs_dim = int(space.n)
        elif isinstance(space, spaces.Box):
            self._one_hot = None
            self.obs_dim = int(np.prod(space.shape))
        else:
            msg = f"Observation space {space} is not supported: use Box or Discrete, or flatten it with a wrapper."
            raise TypeError(msg)
        self._env = env
        self.name = env.spec.id if env.spec is not None else type(env).__name__
        self.n_actions = int(env.action_space.n)
        spec_steps = env.spec.max_episode_steps if env.spec is not None else None
        self.max_episode_steps = max_episode_steps or spec_steps or 10_000

    def _encode(self, obs: Any) -> np.ndarray:  # noqa: ANN401
        if self._one_hot is not None:
            out = np.zeros(self._one_hot, np.float32)
            out[int(obs)] = 1.0
            return out
        return np.asarray(obs, dtype=np.float32).ravel()

    def reset(self, seed: int) -> np.ndarray:
        """Start an episode with the given seed."""
        obs, _ = self._env.reset(seed=seed)
        return self._encode(obs)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        """Return (observation, reward, terminated, truncated)."""
        obs, r, term, trunc, _ = self._env.step(int(action))
        return self._encode(obs), float(r), bool(term), bool(trunc)


def as_env(env: Any) -> Env:  # noqa: ANN401
    """Accept our :class:`Env` or a Gymnasium environment."""
    if isinstance(env, Env):
        return env
    if hasattr(env, "observation_space") and hasattr(env, "action_space"):
        return GymnasiumEnv(env)
    missing = [a for a in ENV_ATTRIBUTES if not hasattr(env, a)]
    msg = (
        f"Unsupported environment {type(env).__name__}: expected a Gymnasium env or an object with "
        f"{', '.join(ENV_ATTRIBUTES)} (see probly_rl.env.Env). Missing: {', '.join(missing)}."
    )
    raise TypeError(msg)
