"""Environment adapters with flat observations and integer actions.

Interface: reset(seed) -> observation; step(action) -> observation, reward,
terminated, truncated. This matches the small Deep Sea project interface.
Only constructing Curling imports the physical simulator; agents stay independent.
"""
from __future__ import annotations

from typing import Protocol
import numpy as np

ACTIONS = np.array([(angle, speed) for angle in np.linspace(-1, 1, 9)
                    for speed in np.linspace(-1, 1, 5)], dtype=np.float32)


class Env(Protocol):
    """Minimal contract accepted by the standalone training runner."""

    name: str
    obs_dim: int
    n_actions: int
    max_episode_steps: int
    last_info: dict
    action_values: np.ndarray | None

    def reset(self, seed: int) -> np.ndarray:
        """Return the initial flat observation."""
        ...

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        """Execute a discrete action and return a transition."""
        ...

    def close(self) -> None:
        """Release environment resources."""
        ...


def _validate_action(action, n_actions):
    if not isinstance(action, (int, np.integer)) or not 0 <= action < n_actions:
        raise ValueError(f"Expected integer action in [0, {n_actions}).")
    return int(action)


class CurlingEnv:
    """Adapt the continuous 3v3 simulator to 45 discrete shot commands.

    Args:
        gui: Whether to open the interactive physics viewer.

    Notes:
        Only one active Curling environment per process is supported. Close it
        before creating/resetting another; use separate processes for parallelism.
    """

    name = 'curling'
    obs_dim = 39
    n_actions = len(ACTIONS)
    max_episode_steps = 3

    def __init__(self, gui=False):
        from curling_env import ShotEnv
        self._env = ShotEnv(gui=gui)
        self.action_values = ACTIONS.copy()
        self.last_info = {}

    def reset(self, seed=0):
        """Reset the physical board using the original episode seed mapping."""
        obs, self.last_info = self._env.reset(seed=seed)
        return obs

    def step(self, action):
        """Map an action index to angle/speed and execute one complete shot."""
        action = _validate_action(action, self.n_actions)
        obs, reward, terminated, truncated, self.last_info = self._env.step(self.action_values[action])
        return obs, float(reward), bool(terminated), bool(truncated)

    def close(self):
        """Disconnect the physical simulator."""
        self._env.close()


class DeepSeaEnv:
    """Optional bsuite adapter, using the same settings as the team benchmark.

    Args:
        size: Grid width and episode horizon.
        mapping_seed: Fixed action-map seed shared across compared methods.

    Notes:
        In this deterministic setup, reset's training seed does not randomize the
        board. Network/exploration seeds vary independently of the fixed mapping.
    """

    action_values = None

    def __init__(self, size=10, mapping_seed=42):
        if size < 2:
            raise ValueError('Deep Sea size must be at least two.')
        try:
            from bsuite.environments.deep_sea import DeepSea
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError('Deep Sea requires the optional bsuite dependency.') from exc
        self._env = DeepSea(size=size, deterministic=True, randomize_actions=True,
                            mapping_seed=mapping_seed)
        self.name = f'deepsea{size}'
        self.obs_dim = size * size
        self.n_actions = int(self._env.action_spec().num_values)
        self.max_episode_steps = size
        self.last_info = {}

    def reset(self, seed=0):
        """Reset the fixed deterministic task; seed is accepted for API parity."""
        self.last_info = {}
        return np.asarray(self._env.reset().observation, dtype=np.float32).ravel()

    def step(self, action):
        """Execute a bsuite action and expose a flat transition."""
        ts = self._env.step(_validate_action(action, self.n_actions))
        return np.asarray(ts.observation, dtype=np.float32).ravel(), float(ts.reward), bool(ts.last()), False

    def close(self):
        """No external resources are allocated by this adapter."""


class GymnasiumEnv:
    """Wrap an existing Gymnasium env with discrete actions and Box observations.

    Args:
        env: Initialized Gymnasium environment.
        max_episode_steps: Informational horizon if the env has no spec.
    """

    action_values = None

    def __init__(self, env, max_episode_steps=10000):
        from gymnasium import spaces
        if not isinstance(env.action_space, spaces.Discrete):
            raise TypeError('Expected a Discrete action space; discretize continuous actions first.')
        if not isinstance(env.observation_space, spaces.Box):
            raise TypeError('Expected Box observations; provide an encoder for other spaces.')
        self._env = env
        self.name = type(env).__name__
        self.obs_dim = int(np.prod(env.observation_space.shape))
        self.n_actions = int(env.action_space.n)
        self.max_episode_steps = getattr(getattr(env, 'spec', None), 'max_episode_steps', None) or max_episode_steps
        self.last_info = {}

    def reset(self, seed=0):
        """Reset and flatten the observation."""
        obs, self.last_info = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32).ravel()

    def step(self, action):
        """Preserve termination and truncation as separate flags."""
        obs, reward, terminated, truncated, self.last_info = self._env.step(_validate_action(action, self.n_actions))
        return np.asarray(obs, dtype=np.float32).ravel(), float(reward), bool(terminated), bool(truncated)

    def close(self):
        """Close the wrapped environment."""
        self._env.close()


def make_env(name='curling', *, gui=False, mapping_seed=42):
    """Build Curling or optional Deep Sea without importing an agent.

    Args:
        name: curling, slidestop, 3v3, or deepsea followed by a grid size.
        gui: Display the Curling simulator.
        mapping_seed: Action-map seed for Deep Sea.

    Returns:
        An environment implementing the flat discrete-action interface.
    """
    if name in ('curling', 'slidestop', '3v3'):
        return CurlingEnv(gui=gui)
    if name.startswith('deepsea') and name[7:].isdigit():
        return DeepSeaEnv(int(name[7:]), mapping_seed=mapping_seed)
    raise ValueError(f'Unknown environment {name!r}; use curling or deepseaN.')
