"""Evaluate optimistic action selection and pair it with saved frozen DQN results."""
import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

import evaluate_probly_lcb as previous
from observe_uncertainty import FrozenDQN, write_csv
from run_baseline import digest, write_json

SCENARIOS = ("standard", "wind")
POLICIES = ("greedy", "pessimistic", "optimistic")
OUTCOMES = ("landing", "crash", "out_of_bounds", "timeout", "unknown")


def load_reference(root, estimator_path):
    config_path = root / "evaluation_config.json"
    episodes_path = root / "episodes.csv"
    config = json.loads(config_path.read_text())
    expected = {
        "ensemble_count": 1, "checkpoint_training_steps": previous.STEP,
        "epsilon": 0, "smoke": False, "reset_seeds": list(previous.SEEDS),
        "betas": [0, 1], "device": "cpu",
        "action_rule": "argmax(Q_mean - beta * Q_std), with lowest-index tie break",
        "evaluation_source_sha256": digest(Path(previous.__file__)),
        "estimator_sha256": digest(estimator_path),
        "python": sys.version, "platform": platform.platform(),
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Reference evaluation provenance does not match.")
    if any(version(name) != recorded for name, recorded in config["packages"].items()):
        raise ValueError("Use the same dependency versions as the reference evaluation.")
    members = config["members"]
    if [member["training_seed"] for member in members] != previous.TRAINING_SEEDS:
        raise ValueError("Unexpected ensemble members.")
    if any(digest(Path(member["path"])) != member["sha256"] for member in members):
        raise ValueError("A source checkpoint hash does not match.")

    with episodes_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = Counter((row["scenario"], row["beta"], int(row["reset_seed"])) for row in rows)
    if keys != Counter((scenario, beta, seed) for scenario in SCENARIOS
                       for beta in ("0", "1") for seed in previous.SEEDS):
        raise ValueError("Reference episodes do not cover every scenario, policy, and reset seed.")
    for row in rows:
        row["policy"] = POLICIES[int(row["beta"])]
        row["source"] = "reused"
    return config, rows, {p.name: digest(p) for p in (config_path, episodes_path)}


def rollout(env, estimator, scenario, seed):
    started = perf_counter()
    state, _ = env.reset(seed=seed)
    reward_sum, length, vs_greedy, vs_pessimistic, greedy_vs_pessimistic = 0.0, 0, 0, 0, 0
    while True:
        q_mean, q_std = estimator.q_with_uncertainty(state[np.newaxis])
        mean_q, std_q = q_mean[0], q_std[0]
        greedy = int(np.argmax(mean_q))
        pessimistic = int(np.argmax(mean_q - std_q))
        optimistic = int(np.argmax(mean_q + std_q))
        vs_greedy += optimistic != greedy
        vs_pessimistic += optimistic != pessimistic
        greedy_vs_pessimistic += greedy != pessimistic
        state, reward, terminated, truncated, _ = env.step(optimistic)
        reward_sum += reward
        length += 1
        if terminated or truncated:
            break
    lander = env.unwrapped
    collision = bool(lander.game_over)
    outside = bool(abs(state[0]) >= 1)
    sleeping = not lander.lander.awake
    if terminated and collision:
        outcome = "crash"
    elif terminated and outside:
        outcome = "out_of_bounds"
    elif terminated and sleeping:
        outcome = "landing"
    elif truncated and not terminated:
        outcome = "timeout"
    else:
        outcome = "unknown"
    return {
        "scenario": scenario, "policy": "optimistic", "source": "new", "beta": -1,
        "reset_seed": seed, "reward": reward_sum, "length": length, "outcome": outcome,
        "terminated": terminated, "truncated": truncated, "body_contact": collision,
        "out_of_bounds": outside, "sleeping": sleeping,
        "disagreeing_actions": greedy_vs_pessimistic,
        "disagreement_rate": greedy_vs_pessimistic / length,
        "optimistic_vs_greedy_action_differences": vs_greedy,
        "optimistic_vs_pessimistic_action_differences": vs_pessimistic,
        "optimistic_vs_greedy_action_difference_rate": vs_greedy / length,
        "optimistic_vs_pessimistic_action_difference_rate": vs_pessimistic / length,
        "runtime_seconds": perf_counter() - started,
    }


def summarize(rows, seeds):
    summary, pairs = [], []
    index = {(row["scenario"], row["policy"], int(row["reset_seed"])): row for row in rows}
    for scenario in SCENARIOS:
        for seed in seeds:
            returns = {policy: float(index[scenario, policy, seed]["reward"]) for policy in POLICIES}
            pairs.append({
                "scenario": scenario, "reset_seed": seed,
                **{f"return_{policy}": returns[policy] for policy in POLICIES},
                "optimistic_minus_greedy": returns["optimistic"] - returns["greedy"],
                "optimistic_minus_pessimistic": returns["optimistic"] - returns["pessimistic"],
            })
        for policy in POLICIES:
            episodes = [index[scenario, policy, seed] for seed in seeds]
            outcomes = Counter(ep["outcome"] for ep in episodes)
            rewards = [float(ep["reward"]) for ep in episodes]
            total_steps = sum(int(ep["length"]) for ep in episodes)
            summary.append({
                "scenario": scenario, "policy": policy, "episodes": len(episodes),
                "mean_return": mean(rewards), "return_sample_sd": stdev(rewards),
                "mean_length": total_steps / len(episodes),
                **{f"{outcome}_rate": outcomes[outcome] / len(episodes) for outcome in OUTCOMES},
                **{f"optimistic_vs_{other}_rate": (
                    sum(ep[f"optimistic_vs_{other}_action_differences"] for ep in episodes) / total_steps
                    if policy == "optimistic" else ""
                ) for other in POLICIES[:2]},
            })
    return summary, pairs


def plots(output, summary, pairs):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, scenario in zip(axes, SCENARIOS):
        panel = [row for row in pairs if row["scenario"] == scenario]
        ax.axhline(0, color="#333", linewidth=1)
        for comparator, color in (("greedy", "#147388"), ("pessimistic", "#b14a25")):
            values = [row[f"optimistic_minus_{comparator}"] for row in panel]
            ax.scatter([row["reset_seed"] for row in panel], values, s=14, alpha=.65,
                       color=color, label=f"vs {comparator}")
            ax.axhline(mean(values), color=color, linestyle="--")
        ax.set(title=scenario.capitalize(), xlabel="Reset seed")
        ax.legend()
    axes[0].set_ylabel("Paired return difference (optimistic minus comparator)")
    fig.savefig(output / "paired_returns.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, scenario in zip(axes, SCENARIOS):
        panel = [row for row in summary if row["scenario"] == scenario]
        x = np.arange(4)
        for offset, row, color in zip((-.24, 0, .24), panel, ("#526579", "#b14a25", "#147388")):
            ax.bar(x + offset, [100 * row[f"{outcome}_rate"] for outcome in OUTCOMES[:4]],
                   width=.22, label=row["policy"].capitalize(), color=color)
        ax.set(title=scenario.capitalize(), ylim=(0, 100))
        ax.set_xticks(x, ["Landing", "Crash", "Out of bounds", "Timeout"], rotation=18)
        ax.legend()
    axes[0].set_ylabel("Episodes (%)")
    fig.savefig(output / "outcomes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Saved greedy/pessimistic comparison")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.rl_uncertainty.uncertainty import ensemble

    reference = args.reference.resolve()
    config, reused, hashes = load_reference(reference, Path(ensemble.__file__))
    args.output.mkdir()
    write_json(args.output / "evaluation_config.json", {
        **config, "policies": list(POLICIES), "betas": [0, 1, -1],
        "action_rule": "argmax(Q_mean - beta * Q_std), beta=-1 is optimistic; lowest-index tie break",
        "action_disagreement": (
            "Both rules use the same visited state for each comparison. "
            "Optimistic comparisons are evaluated on optimistic trajectories only. "
            "Legacy disagreement fields compare greedy with pessimistic."
        ),
        "reference_path": str(reference), "reference_files_sha256": hashes,
        "evaluation_source_sha256": digest(Path(__file__)),
    })

    torch.set_num_threads(config["torch_threads"])
    started = perf_counter()
    new = []
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        estimator = ensemble.EnsembleEstimator([FrozenDQN(member["path"]) for member in config["members"]])
        for scenario in SCENARIOS:
            env = gym.make(config["environment"], enable_wind=scenario == "wind",
                           max_episode_steps=config["episode_limit"], **config["wind"])
            try:
                new.extend(rollout(env, estimator, scenario, seed) for seed in previous.SEEDS)
            finally:
                env.close()
            print(f"Finished {scenario}: {len(previous.SEEDS)} optimistic episodes", flush=True)
    elapsed = perf_counter() - started

    if any(digest(reference / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Reference results changed during evaluation.")
    if any(digest(Path(m["path"])) != m["sha256"] for m in config["members"]):
        raise ValueError("Checkpoint changed during evaluation.")
    episodes = reused + new
    columns = list(dict.fromkeys([*reused[0], *new[0]]))
    write_csv(args.output / "episodes.csv", columns,
              ([row.get(column, "") for column in columns] for row in episodes))
    summary, pairs = summarize(episodes, previous.SEEDS)
    for filename, rows in (("summary.csv", summary), ("paired_comparison.csv", pairs)):
        write_csv(args.output / filename, list(rows[0]), (row.values() for row in rows))
    write_json(args.output / "runtime.json", {"optimistic_evaluation_wall_seconds": elapsed})
    plots(args.output, summary, pairs)


if __name__ == "__main__":
    main()
