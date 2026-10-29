"""Roll out a frozen greedy mean-Q ensemble and log every member's Q-vector."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import torch


@dataclass
class EpisodeLog:
    """Per-step record of one episode.

    Attributes:
        observations: Observations the policy acted on, shape (T, D).
        q_values: Member Q-vectors for those observations, shape (T, K, A).
        actions: Executed actions, shape (T,).
        rewards: Rewards received, shape (T,).
        info: Final environment info plus any caller fields.
    """

    observations: np.ndarray
    q_values: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    info: dict = field(default_factory=dict)


@torch.no_grad()
def member_q_values(members: Sequence[torch.nn.Module], observation: np.ndarray) -> torch.Tensor:
    """Return member Q-values of shape (K, A) for one observation, in float32."""
    tensor = torch.as_tensor(observation, dtype=torch.float32)
    return torch.stack([member(tensor) for member in members])


def rollout_ensemble(
    members: Sequence[torch.nn.Module],
    reset: Callable[[], np.ndarray],
    step: Callable[[int], tuple[np.ndarray, float, bool, bool, dict]],
    max_steps: int,
) -> EpisodeLog:
    """Act greedily on the members' mean Q-values and log all member outputs.

    The members are used read-only and are never updated.

    Args:
        members: Frozen Q-networks mapping one observation to A action values.
        reset: Callable that resets the environment and returns the first observation.
        step: Gymnasium-style step returning (obs, reward, terminated, truncated, info).
        max_steps: Hard cap on decisions, as a safety net.

    Returns:
        The episode log.
    """
    observation = reset()
    observations, q_values, actions, rewards = [], [], [], []
    info: dict = {}
    terminated = truncated = False
    for _ in range(max_steps):
        q = member_q_values(members, observation)
        action = int(q.mean(dim=0).argmax())
        observations.append(np.asarray(observation, dtype=np.float32))
        q_values.append(q.numpy())
        actions.append(action)
        observation, reward, terminated, truncated, info = step(action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    return EpisodeLog(
        observations=np.stack(observations),
        q_values=np.stack(q_values),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards),
        info=dict(info, terminated=bool(terminated), truncated=bool(truncated)),
    )


def pack_episodes(logs: Sequence[EpisodeLog]) -> dict[str, np.ndarray]:
    """Concatenate ragged episode logs into flat arrays with offsets for ``np.savez``."""
    lengths = np.array([len(log.actions) for log in logs], dtype=np.int64)
    return {
        "offsets": np.concatenate([[0], np.cumsum(lengths)]),
        "observations": np.concatenate([log.observations for log in logs]),
        "q_values": np.concatenate([log.q_values for log in logs]),
        "actions": np.concatenate([log.actions for log in logs]),
        "rewards": np.concatenate([log.rewards for log in logs]),
    }


def unpack_episodes(packed: dict[str, np.ndarray]) -> list[EpisodeLog]:
    """Invert :func:`pack_episodes`; ``info`` is left empty."""
    offsets = packed["offsets"]
    return [
        EpisodeLog(
            observations=packed["observations"][a:b],
            q_values=packed["q_values"][a:b],
            actions=packed["actions"][a:b],
            rewards=packed["rewards"][a:b],
        )
        for a, b in pairwise(offsets)
    ]
