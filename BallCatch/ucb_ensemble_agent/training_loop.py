"""Training loop. Environment-agnostic: the caller passes a Gymnasium-style env and an evaluator.

Keeping the environment and the evaluation outside this package keeps ``ballcatch360/own`` free of
any import that leads to the shared learner (``experiments/own_replication/run.py`` does the wiring).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
import torch

from ucb_ensemble_agent import action_choice as actions
from ucb_ensemble_agent.agent_variants import Arm, build_members
from ucb_ensemble_agent.ensemble_learner import EnsembleDQN, LearnerConfig
from ucb_ensemble_agent.replay_buffer import ReplayBuffer
from ucb_ensemble_agent.probly_uncertainty import mean_and_sigma, member_q_values

EPISODE_SEED_STRIDE = 100_000  # episode i of a run with seed s is reset with seed s * 100000 + i (as in Step 3)


class GymEnv(Protocol):
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]: ...
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]: ...


@dataclass
class TrainLog:
    arm: str
    seed: int
    total_steps: int
    config: dict
    curve: list[dict] = field(default_factory=list)
    episodes: int = 0
    train_seconds: float = 0.0
    eval_seconds: float = 0.0
    action_log: list[dict] = field(
        default_factory=list
    )  # per 5k transitions: fraction random / ucb != greedy


def replay_q_stats(agent: EnsembleDQN, buffer: ReplayBuffer, n: int = 5000) -> dict:
    """Per-member max and mean Q on up to ``n`` stored states (fixed index RNG, does not touch training RNG)."""
    idx = np.random.default_rng(0).choice(
        buffer.size, min(n, buffer.size), replace=False
    )
    with torch.no_grad():
        q = member_q_values(
            agent.members, torch.from_numpy(buffer.obs[idx])
        ).numpy()  # (K, B, A)
    return {
        "member_max": q.max(axis=(1, 2)).tolist(),
        "member_mean": q.mean(axis=(1, 2)).tolist(),
        "max": float(q.max()),
        "finite": bool(np.isfinite(q).all()),
    }


def choose_action(
    arm: Arm, q: torch.Tensor, updates: int, rng: np.random.Generator
) -> tuple[int, bool, bool]:
    """Training action from member Q (K, 1, A). Returns (action, was_random, differs_from_greedy)."""
    mu, sigma = mean_and_sigma(q)
    mu, sigma = mu[0], sigma[0]
    greedy = actions.greedy(mu)
    if arm.explore == "eps":
        action = actions.epsilon_greedy(mu, actions.epsilon(updates), rng)
    elif arm.explore == "ucb":
        action = actions.ucb(mu, sigma)
    elif arm.explore == "greedy":
        action = greedy
    else:
        msg = f"unknown exploration rule {arm.explore!r}"
        raise ValueError(msg)
    return action, arm.explore == "eps" and action != greedy, action != greedy


def train(
    arm: Arm,
    seed: int,
    env: GymEnv,
    total_steps: int,
    eval_every: int,
    evaluate: Callable[[torch.nn.ModuleList], dict[str, Any]],
    config: LearnerConfig | None = None,
    on_checkpoint: Callable[[TrainLog, EnsembleDQN], None] | None = None,
) -> tuple[EnsembleDQN, TrainLog]:
    """Train ``arm`` for ``total_steps`` transitions; call ``evaluate(members)`` every ``eval_every``.

    One gradient update per transition once ``learning_starts`` transitions are stored.
    """
    cfg = config or LearnerConfig()
    members = build_members(arm, seed)
    agent = EnsembleDQN(members, cfg)
    rng = np.random.default_rng(seed)
    log = TrainLog(
        arm.name, seed, total_steps, {"arm": asdict(arm), "learner": asdict(cfg)}
    )
    base = seed * EPISODE_SEED_STRIDE
    obs, _ = env.reset(seed=base)
    buffer = ReplayBuffer(obs_dim=int(np.asarray(obs).size), capacity=cfg.buffer_size)
    episode = 0
    n_random = n_differs = 0
    start = time.perf_counter()
    t_train = time.perf_counter()
    for step in range(1, total_steps + 1):
        with torch.no_grad():
            q = member_q_values(
                members, torch.as_tensor(obs, dtype=torch.float32)[None]
            )
        action, was_random, differs = choose_action(arm, q, agent.updates, rng)
        n_random += was_random
        n_differs += differs
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        if step >= cfg.learning_starts:
            agent.update(buffer.sample(cfg.batch_size, rng))
        if terminated or truncated:
            episode += 1
            obs, _ = env.reset(seed=base + episode)
        else:
            obs = next_obs
        if step % 5000 == 0:
            log.action_log.append(
                {
                    "step": step,
                    "updates": agent.updates,
                    "epsilon": actions.epsilon(agent.updates),
                    "frac_random": n_random / 5000,
                    "frac_not_greedy": n_differs / 5000,
                }
            )
            n_random = n_differs = 0
        if step % eval_every == 0:
            log.train_seconds += time.perf_counter() - t_train
            t_eval = time.perf_counter()
            result = evaluate(members)
            log.eval_seconds += time.perf_counter() - t_eval
            log.curve.append(
                {
                    "step": step,
                    "updates": agent.updates,
                    "target_syncs": agent.target_syncs,
                    "episodes": episode,
                    "eval": result,
                    "q_replay_states": replay_q_stats(agent, buffer),
                    "params_finite": all(
                        bool(torch.isfinite(p).all()) for p in members.parameters()
                    ),
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            log.episodes = episode
            if on_checkpoint is not None:
                on_checkpoint(log, agent)
            t_train = time.perf_counter()
    log.episodes = episode
    return agent, log
