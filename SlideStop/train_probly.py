"""Matched-budget 3v3 DQN/probly experiments. One transition = one physical shot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import time

from agents import Agent as Agent
from agents import make_agent
from agents import network as network
from envs import ACTIONS as ACTIONS
from envs import make_env
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def evaluate(agent, episodes, start_seed, tag, env_name="curling"):
    """Evaluate sequentially in a fresh environment with no exploration."""
    env = make_env(env_name)
    rows = []
    try:
        for e in range(episodes):
            obs = env.reset(seed=start_seed + e)
            total_reward = 0.0
            done = False
            rng = np.random.default_rng(start_seed + e + 900000)
            while not done:
                if agent is None:
                    a = int(rng.integers(env.n_actions))
                else:
                    a = agent.act(obs)
                obs, reward, terminated, truncated = env.step(a)
                done = terminated or truncated
                total_reward += reward
            info = env.last_info
            rows.append(
                dict(
                    policy=tag,
                    episode_seed=start_seed + e,
                    reward=total_reward,
                    valid_shots=info.get("valid_shots", ""),
                    reason=info.get("reason", "COMPLETE"),
                )
            )
    finally:
        env.close()
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args, variant, seed):
    rng = np.random.default_rng(seed)
    sampler = random.Random(seed)
    env_name = getattr(args, "env", "curling")
    env = make_env(env_name)
    agent = make_agent(env, variant, seed, gamma=getattr(args, "gamma", 1.0))
    run = args.output / f"{variant}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    buffer, curves, decisions = [], [], []
    start = time.perf_counter()
    episode = 0
    obs = env.reset(seed=seed * 100000)
    episode_return = 0.0
    try:
        for step in range(1, args.steps + 1):
            a, decision = agent.select_action(
                obs, explore=True, step=step, total_steps=args.steps, beta=args.beta, rng=rng
            )
            if variant == "ens_ucb":
                decisions.append(dict(step=step, **decision))
            ns, reward, terminated, truncated = env.step(a)
            done = terminated or truncated
            episode_return += reward
            mask = np.ones(1) if agent.k == 1 else (rng.random(agent.k) < 0.8).astype(float)
            buffer.append((obs.copy(), a, reward, ns.copy(), terminated, mask))
            if len(buffer) > 50000:
                buffer.pop(0)
            loss = agent.update(sampler.sample(buffer, 64)) if len(buffer) >= 64 else 0.0
            if step % 100 == 0:
                agent.sync()
            obs = ns
            if done:
                episode += 1
                curves.append(
                    dict(
                        step=step,
                        episode=episode,
                        reward=episode_return,
                        loss=loss,
                        elapsed_seconds=time.perf_counter() - start,
                    )
                )
                obs = env.reset(seed=seed * 100000 + episode)
                episode_return = 0.0
            if step % 300 == 0:
                print(
                    f"{variant} seed={seed} step={step}/{args.steps} recent_reward={np.mean([r['reward'] for r in curves[-50:]]):.3f} seconds={time.perf_counter() - start:.1f}",
                    flush=True,
                )
    finally:
        env.close()
    config = dict(
        steps=args.steps,
        seed=seed,
        beta=args.beta,
        members=agent.k,
        switch_fraction=0.3,
        mask_probability=0.8,
        gamma=agent.gamma,
        env=env_name,
        target_interval=100,
        batch_size=64,
        learning_rate=0.0003,
        train_seconds=time.perf_counter() - start,
    )
    agent.save(run / "model.pt", config, action_values=env.action_values)
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if curves:
        write_csv(run / "training.csv", curves)
    if decisions:
        write_csv(run / "decisions.csv", decisions)
    rows = evaluate(agent, args.eval_episodes, 9000000, variant, env_name)
    for row in rows:
        row["train_seed"] = seed
    write_csv(run / "evaluation.csv", rows)
    print(f"EVAL {variant} seed={seed} mean={np.mean([r['reward'] for r in rows]):.3f}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="curling", help="curling or deepseaN (optional bsuite)")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    p.add_argument(
        "--variants", nargs="+", choices=["dqn", "ens_eps", "ens_ucb"], default=["dqn", "ens_eps", "ens_ucb"]
    )
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--output", type=Path, default=ROOT / "results")
    args = p.parse_args()
    if args.steps < 3 or args.eval_episodes < 1:
        p.error("steps >= 3, eval-episodes >= 1 required")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for variant in args.variants:
            rows.extend(train(args, variant, seed))
    baseline = evaluate(None, args.eval_episodes, 9000000, "random", args.env)
    for row in baseline:
        row["train_seed"] = -1
    rows.extend(baseline)
    write_csv(args.output / "evaluation_all.csv", rows)
    summary = {}
    for variant in args.variants + ["random"]:
        rewards = np.array([r["reward"] for r in rows if r["policy"] == variant])
        summary[variant] = dict(mean=float(rewards.mean()), win_rate=float((rewards > 0).mean()), n=len(rewards))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
