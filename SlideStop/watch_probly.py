"""Watch a saved probly Q ensemble in the original 3v3 simulator."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from agents import Agent
from envs import ACTIONS, make_env
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=9000000)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    agent = Agent.load(args.model)
    if agent.obs_dim != 39 or agent.n_actions != len(ACTIONS):
        raise ValueError("This viewer requires a Curling checkpoint.")
    if agent.checkpoint_actions is not None and not np.allclose(agent.checkpoint_actions, ACTIONS):
        raise ValueError("Checkpoint action mapping differs from the Curling environment.")
    env = make_env("curling", gui=not args.headless)
    try:
        for episode in range(args.episodes):
            obs = env.reset(seed=args.seed + episode)
            done = False
            while not done:
                q, sigma = agent.values(obs)
                a = int(q.argmax())
                print(f"action={a}, Q={q[a]:.3f}, uncertainty={sigma[a]:.3f}", flush=True)
                obs, r, terminated, truncated = env.step(a)
                done = terminated or truncated
                info = env.last_info
            print(f"FINAL SCORE {r:+.0f}; {info}", flush=True)
            if not args.headless:
                time.sleep(2)
    finally:
        env.close()


if __name__ == "__main__":
    main()
