"""Sanity checks: the task is solvable, random play rarely succeeds, agents run.

    python test_env.py
"""

from __future__ import annotations

import time

import numpy as np

from agents import VARIANTS, make_agent
from arm_push_env import DIFFICULTIES, make_env


def rollout(env, policy, seeds):
    wins = 0
    for s in seeds:
        obs = env.reset(seed=s)
        done = False
        while not done:
            obs, _, terminated, truncated = env.step(policy(obs))
            done = terminated or truncated
        wins += env.last_info["success"]
    return wins


def main():
    seeds = range(9_000_000, 9_000_030)
    for d in DIFFICULTIES:
        env = make_env(d)
        t = time.perf_counter()
        scripted = rollout(env, lambda o: env.scripted_action(), seeds)
        rng = np.random.default_rng(0)
        random = rollout(env, lambda o: int(rng.integers(env.n_actions)), seeds)
        print(f"{d:6s}: scripted pusher {scripted}/30, random policy {random}/30 ({time.perf_counter() - t:.1f}s)")
        assert scripted >= 12, "scripted pusher should solve many layouts; physics setup looks wrong"
        env.close()
    env = make_env("easy")
    for v in VARIANTS:
        agent = make_agent(env, v, seed=0)
        agent.begin_episode()
        obs = env.reset(seed=0)
        a, info = agent.select_action(obs, explore=True, step=10, total_steps=100)
        assert 0 <= a < env.n_actions
        print(f"agent {v:8s} ok (members={agent.k}, sigma={info['sigma']:.4f})")
    env.close()
    print("all checks passed")


if __name__ == "__main__":
    main()
