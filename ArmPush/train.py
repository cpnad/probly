"""Train DQN / probly-ensemble agents on ArmPush with periodic greedy evaluation.

Examples
    # quick pilot: is the task learnable, and how hard is each difficulty for DQN?
    python train.py --variants dqn --difficulties easy medium hard --seeds 7 17 27 --steps 100000

    # full comparison, 4 processes in parallel
    python train.py --variants dqn ens_eps ens_ts ens_ucb --difficulties medium \
        --seeds 7 17 27 37 47 57 67 77 87 97 --steps 150000 --workers 4

Each run writes results/<difficulty>/<variant>_seed<seed>/ with
    config.json       all settings
    eval_curve.csv    greedy success rate on fixed test layouts during training
    training.csv      one row per training episode (includes exploration)
    model.pt          final weights
Finished runs are skipped, so an interrupted batch can simply be restarted.
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from agents import VARIANTS, make_agent
from arm_push_env import DIFFICULTIES, make_env

ROOT = Path(__file__).resolve().parent
EVAL_SEED_BASE = 9_000_000  # test layouts are never used for training


class Replay:
    """Fixed-size numpy ring buffer with per-transition bootstrap masks."""

    def __init__(self, capacity, obs_dim, k):
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.ns = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.m = np.ones((capacity, k), np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, s, a, r, ns, d, m):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.ns[i], self.d[i], self.m[i] = s, a, r, ns, d, m
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng, n):
        idx = rng.integers(self.size, size=n)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.d[idx], self.m[idx]


def evaluate(agent, env, episodes):
    """Greedy evaluation on fixed test layouts. Returns success rate and mean steps of successes."""
    successes, steps = 0, []
    for e in range(episodes):
        obs = env.reset(seed=EVAL_SEED_BASE + e)
        done = False
        while not done:
            obs, _, terminated, truncated = env.step(agent.act(obs))
            done = terminated or truncated
        if env.last_info["success"]:
            successes += 1
            steps.append(env.last_info["steps"])
    return successes / episodes, (float(np.mean(steps)) if steps else float("nan"))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_one(job):
    cfg, variant, difficulty, seed = job
    torch.set_num_threads(1)
    run = Path(cfg["output"]) / difficulty / f"{variant}_seed{seed}"
    if (run / "model.pt").exists() and not cfg["overwrite"]:
        print(f"skip {run} (already finished)", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 12345)
    env = make_env(difficulty, max_episode_steps=cfg["max_episode_steps"])
    eval_env = make_env(difficulty, max_episode_steps=cfg["max_episode_steps"])
    agent = make_agent(
        env, variant, seed, gamma=cfg["gamma"], hidden=cfg["hidden"], learning_rate=cfg["lr"], beta=cfg["beta"],
        eps_end=cfg["eps_end"], eps_decay_fraction=cfg["eps_decay_fraction"],
        target_clip=None if cfg["no_target_clip"] else (0.0, 1.0),
    )
    buffer = Replay(cfg["buffer"], env.obs_dim, agent.k)
    total = cfg["steps"]
    episodes, curve = [], []
    start = time.perf_counter()
    episode, ep_return, ep_changed, ep_sigma, ep_len, ep_qmax = 0, 0.0, 0, 0.0, 0, -np.inf
    obs = env.reset(seed=seed * 1_000_000)
    agent.begin_episode()
    loss = 0.0
    try:
        for step in range(1, total + 1):
            a, info = agent.select_action(
                obs, explore=True, step=step, total_steps=total, learning_starts=cfg["learning_starts"]
            )
            ns, r, terminated, truncated = env.step(a)
            mask = np.ones(agent.k) if agent.k == 1 else (rng.random(agent.k) < cfg["mask_prob"]).astype(np.float32)
            buffer.add(obs, a, r, ns, float(terminated), mask)
            ep_return += r
            ep_changed += info["changed_from_greedy"]
            ep_sigma += info["mean_sigma"]
            ep_qmax = max(ep_qmax, info["q"])
            ep_len += 1
            if step > cfg["learning_starts"] and step % cfg["train_freq"] == 0:
                loss = agent.update(*buffer.sample(rng, cfg["batch"]))
                if cfg["tau"] > 0:
                    agent.soft_update(cfg["tau"])
            if cfg["tau"] <= 0 and step % cfg["target_interval"] == 0:
                agent.sync()
            obs = ns
            if terminated or truncated:
                episode += 1
                episodes.append(
                    dict(
                        step=step, episode=episode, success=int(env.last_info["success"]), reason=env.last_info["reason"],
                        length=ep_len, explore_changed_fraction=round(ep_changed / ep_len, 4),
                        mean_sigma=round(ep_sigma / ep_len, 5), max_q=round(float(ep_qmax), 4), loss=round(loss, 6),
                    )
                )
                obs = env.reset(seed=seed * 1_000_000 + episode)
                agent.begin_episode()
                ep_return, ep_changed, ep_sigma, ep_len, ep_qmax = 0.0, 0, 0.0, 0, -np.inf
            if step % cfg["eval_interval"] == 0 or step == total:
                sr, st = evaluate(agent, eval_env, cfg["eval_episodes"])
                train_sr = np.mean([e["success"] for e in episodes[-100:]]) if episodes else 0.0
                qs = agent.q_stats(buffer.sample(rng, min(1024, buffer.size))[0]) if buffer.size else dict(q_mean=0, q_max=0)
                curve.append(
                    dict(step=step, success_rate=sr, mean_success_steps=st, train_success_last100=round(train_sr, 4),
                         q_mean=round(qs["q_mean"], 4), q_max=round(qs["q_max"], 4),
                         elapsed_seconds=round(time.perf_counter() - start, 1))
                )
                write_csv(run / "eval_curve.csv", curve)
                print(f"[{difficulty}] {variant} seed={seed} step={step}/{total} eval_success={sr:.2f} "
                      f"train_success(last100)={train_sr:.2f} q_max={qs['q_max']:.2f} {time.perf_counter() - start:.0f}s",
                      flush=True)
                if qs["q_max"] > 1.5:
                    print(f"  WARNING: Q-values above 1.5 in {run.name} - training may be diverging", flush=True)
    finally:
        env.close()
        eval_env.close()
    config = dict(cfg, variant=variant, difficulty=difficulty, seed=seed, members=agent.k,
                  cube_target_distance=DIFFICULTIES[difficulty], train_seconds=round(time.perf_counter() - start, 1))
    config["output"] = str(config["output"])
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_csv(run / "training.csv", episodes)
    agent.save(run / "model.pt", config)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--difficulties", nargs="+", choices=list(DIFFICULTIES), default=["medium"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    ap.add_argument("--steps", type=int, default=150_000, help="environment steps per run")
    ap.add_argument("--max-episode-steps", type=int, default=50)
    ap.add_argument("--eval-interval", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--learning-starts", type=int, default=5_000, help="random steps before learning, all variants")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--train-freq", type=int, default=2, help="env steps per gradient update")
    ap.add_argument("--target-interval", type=int, default=1_000, help="hard target sync interval (only if --tau 0)")
    ap.add_argument("--tau", type=float, default=0.005,
                    help="soft target update rate per gradient step; 0 = hard sync every --target-interval steps")
    ap.add_argument("--no-target-clip", action="store_true",
                    help="disable clipping TD targets to [0, 1] (reproduces the original, unstable setup)")
    ap.add_argument("--mask-prob", type=float, default=0.8, help="bootstrap mask probability per member")
    ap.add_argument("--beta", type=float, default=1.0, help="UCB multiplier (ens_ucb only)")
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-decay-fraction", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    ap.add_argument("--overwrite", action="store_true", help="retrain runs that already finished")
    args = ap.parse_args()

    cfg = {k: v for k, v in vars(args).items() if k not in ("variants", "difficulties", "seeds", "workers")}
    cfg["output"] = str(args.output)
    jobs = [(cfg, v, d, s) for d in args.difficulties for s in args.seeds for v in args.variants]
    print(f"{len(jobs)} runs, {args.workers} worker(s)", flush=True)
    if args.workers <= 1:
        for job in jobs:
            train_one(job)
    else:
        with get_context("spawn").Pool(args.workers) as pool:
            pool.map(train_one, jobs, chunksize=1)


if __name__ == "__main__":
    main()
