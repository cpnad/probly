"""Evaluate frozen DQN weights on reset seeds 2000–2049 with greedy CPU inference.

Seeded runner checkpoints use their adjacent run.json and experiment config.json.
For a standalone checkpoint, supply the known training seeds with --training-seeds.
"""
import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import sys

import torch

from run_baseline import digest, evaluate, write_json
from train_dqn import BASELINE

EVALUATION_SEEDS = tuple(range(2000, 2050))
EPISODE_FIELDS = (
    "checkpoint", "training_steps", "scenario", "episode", "reset_seed",
    "return", "length", "terminated", "truncated", "outcome",
    "collision", "out_of_bounds", "sleeping",
)
OUTCOME_DEFINITIONS = {
    "crash": "Terminated with lander body contact (game_over).",
    "out_of_bounds": "Terminated without body contact and abs(final observation x) >= 1.",
    "landing": "Terminated in bounds with the lander asleep and no body contact.",
    "timeout": "Truncated without termination.",
    "unknown": "Any episode end that does not match the preceding outcomes.",
}


def provenance(checkpoint, supplied_seeds, checkpoint_sha256):
    run_path = checkpoint.parent.parent / "run.json"
    if checkpoint.parent.name == "checkpoints" and run_path.is_file():
        run = json.loads(run_path.read_text())
        entry = next((item for item in run["checkpoints"] if item["file"] == checkpoint.name), None)
        if entry is None or entry["sha256"] != checkpoint_sha256:
            raise ValueError("Checkpoint is missing from run.json or its SHA-256 does not match.")
        config_path = run_path.parent.parent / "config.json"
        seeds = {run["training_seed"]}
        if config_path.is_file():
            seeds.update(json.loads(config_path.read_text())["training_seeds"])
        seeds.update(supplied_seeds or [])
        return sorted(seeds), entry["step"], run["training_seed"], str(run_path)
    if not supplied_seeds:
        raise ValueError("Supply --training-seeds when the checkpoint has no runner metadata.")
    return sorted(set(supplied_seeds)), None, None, None


def summarize(episodes):
    returns = [float(row["return"]) for row in episodes]
    lengths = [int(row["length"]) for row in episodes]
    outcomes = Counter(row["outcome"] for row in episodes)
    count = len(episodes)
    summary = {
        "episode_count": count,
        "mean_reward": mean(returns),
        "reward_sample_std": stdev(returns),
        "mean_episode_length": mean(lengths),
        "episode_length_sample_std": stdev(lengths),
        "min_episode_length": min(lengths),
        "max_episode_length": max(lengths),
    }
    for outcome in OUTCOME_DEFINITIONS:
        summary[f"{outcome}_count"] = outcomes[outcome]
        summary[f"{outcome}_rate"] = outcomes[outcome] / count
    summary["crash_or_out_of_bounds_rate"] = (
        outcomes["crash"] + outcomes["out_of_bounds"]
    ) / count
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--training-seeds", type=int, nargs="+", help="Known training seeds")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    packages = {name: version(name) for name in ("gymnasium", "Box2D", "numpy", "torch")}
    if packages["gymnasium"] != "1.4.0":
        parser.error("Outcome instrumentation is verified for Gymnasium 1.4.0.")
    try:
        checkpoint_sha256 = digest(checkpoint)
        train_seeds, step, train_seed, run_path = provenance(
            checkpoint, args.training_seeds, checkpoint_sha256
        )
        overlap = sorted(set(train_seeds).intersection(EVALUATION_SEEDS))
        if overlap:
            raise ValueError(f"Training seeds overlap the fixed evaluation panel: {overlap}")
        args.output.mkdir()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    torch.set_num_threads(1)
    episodes_path = args.output / "evaluation.csv"
    with episodes_path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(EPISODE_FIELDS)
        evaluate(checkpoint, step, "standard", EVALUATION_SEEDS, writer)
    with episodes_path.open(newline="") as stream:
        summary = summarize(list(csv.DictReader(stream)))

    identity = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "training_step": step,
        "training_seed": train_seed,
        "scenario": "standard",
    }
    with (args.output / "metrics.csv").open("x", newline="") as stream:
        row = {**identity, **summary}
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    write_json(args.output / "evaluation.json", {
        **identity,
        "training_run_metadata": run_path,
        "training_seeds": train_seeds,
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "environment": BASELINE["environment"],
        "episode_limit": BASELINE["episode_limit"],
        "enable_wind": False,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "epsilon": 0,
        "policy": "Greedy argmax Q-value, lowest action index on ties",
        "reward_definition": "Undiscounted sum of episode rewards",
        "length_definition": "Number of environment steps in the episode",
        "standard_deviation": "Sample standard deviation (N-1)",
        "rate_denominator": "All evaluated episodes",
        "outcome_order": list(OUTCOME_DEFINITIONS),
        "outcome_definitions": OUTCOME_DEFINITIONS,
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "packages": packages,
        "metrics": summary,
    })
    print(f"Evaluated {summary['episode_count']} episodes. Results written to {args.output}")


if __name__ == "__main__":
    main()
