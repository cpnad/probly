"""Watch a policy push the cube in the PyBullet viewer.

    python watch.py results/medium/ens_ts_seed7/model.pt
    python watch.py --scripted --difficulty hard     # hand-written reference pusher
    python watch.py --random                         # what pure exploration looks like
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from arm_push_env import DIFFICULTIES, make_env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", type=Path, help="model.pt of a finished run")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--difficulty", choices=list(DIFFICULTIES), default=None)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--start-seed", type=int, default=9_000_000, help="9000000+ are the test layouts")
    ap.add_argument("--delay", type=float, default=0.05, help="seconds between steps")
    args = ap.parse_args()

    agent = None
    difficulty = args.difficulty or "medium"
    if args.model:
        from agents import Agent

        agent = Agent.load(args.model)
        cfg_path = args.model.parent / "config.json"
        if args.difficulty is None and cfg_path.exists():
            difficulty = json.loads(cfg_path.read_text(encoding="utf-8"))["difficulty"]
    elif not (args.scripted or args.random):
        ap.error("give a model.pt, --scripted or --random")

    env = make_env(difficulty, gui=True)
    rng = np.random.default_rng(0)
    try:
        for e in range(args.episodes):
            obs = env.reset(seed=args.start_seed + e)
            done = False
            while not done:
                if agent is not None:
                    a = agent.act(obs)
                elif args.scripted:
                    a = env.scripted_action()
                else:
                    a = int(rng.integers(env.n_actions))
                obs, _, terminated, truncated = env.step(a)
                done = terminated or truncated
                time.sleep(args.delay)
            print(f"episode {e}: {env.last_info['reason']} after {env.last_info['steps']} steps", flush=True)
            time.sleep(0.8)
    finally:
        env.close()


if __name__ == "__main__":
    main()
