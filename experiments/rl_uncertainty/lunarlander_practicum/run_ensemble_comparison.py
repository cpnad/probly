"""Run a paired random-versus-disagreement ensemble experiment in a new directory."""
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
import torch

import evaluate_probly_lcb
from observe_uncertainty import FrozenDQN, write_csv
from run_baseline import digest, write_json
from train_ensemble_dqn import BASELINE, MEMBER_COUNT, MODES, make_estimator, run

TRAINING_SEEDS = tuple(range(5))
RESET_SEEDS = tuple(range(1000, 1020))
OUTCOMES = ("landing", "crash", "out_of_bounds", "timeout", "unknown")
EPISODE_FIELDS = ("training_steps", "reset_seed", "return", "length", "outcome",
                  "terminated", "truncated", "body_contact", "out_of_bounds", "sleeping",
                  "runtime_seconds")


def checkpoint_paths(output, step, entries):
    paths = []
    ordered = sorted(entries, key=lambda entry: entry["member"])
    if [entry["member"] for entry in ordered] != list(range(MEMBER_COUNT)):
        raise ValueError(f"Missing or duplicated ensemble members at step {step}: {output}")
    for entry in ordered:
        path = output / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        paths.append(path)
    return paths


def action_windows(output, checkpoints):
    with (output / "exploration.csv").open(newline="") as stream:
        actions = csv.DictReader(stream)
        previous = 0
        for step in checkpoints:
            exploring = 0
            for expected in range(previous + 1, step + 1):
                row = next(actions)
                if int(row["environment_step"]) != expected:
                    raise ValueError(f"Nonconsecutive action log: {output}")
                exploring += row["exploration_branch"] == "True"
            yield float(row["epsilon"]), exploring / (step - previous)
            previous = step
        if next(actions, None) is not None:
            raise ValueError(f"Action log exceeds training budget: {output}")


def evaluate_run(output, plan):
    config = json.loads((output / "config.json").read_text())
    metadata = json.loads((output / "run.json").read_text())
    if metadata["status"] != "completed" or metadata["training_steps"] != plan["training_steps"]:
        raise ValueError(f"Training did not finish at the planned budget: {output}")
    checkpoints = plan["checkpoint_steps"]
    if {entry["step"] for entry in metadata["checkpoints"]} != set(checkpoints):
        raise ValueError(f"Unexpected checkpoint schedule: {output}")

    rows, metrics = [], []
    started = perf_counter()
    env = gym.make(config["environment"], enable_wind=False, max_episode_steps=config["episode_limit"])
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            windows = action_windows(output, checkpoints)
            for step, (epsilon, exploration_rate) in zip(checkpoints, windows, strict=True):
                entries = [entry for entry in metadata["checkpoints"] if entry["step"] == step]
                paths = checkpoint_paths(output, step, entries)
                updates = sum(entry["optimizer_updates"] for entry in entries)
                estimator = make_estimator([FrozenDQN(path) for path in paths])
                episodes = [evaluate_probly_lcb.evaluate(env, estimator, "standard", 0, seed)
                            for seed in plan["evaluation_reset_seeds"]]
                rows.extend((step, ep.reset_seed, ep.reward, ep.length, ep.outcome, ep.terminated,
                             ep.truncated, ep.body_contact, ep.out_of_bounds, ep.sleeping,
                             ep.runtime_seconds) for ep in episodes)
                counts = Counter(ep.outcome for ep in episodes)
                metrics.append({
                    "mode": config["exploration_mode"], "training_seed": config["training_seed"],
                    "training_steps": step, "eval_episodes": len(episodes),
                    "mean_return": mean(ep.reward for ep in episodes),
                    "episode_return_sample_sd": stdev(ep.reward for ep in episodes),
                    "mean_length": mean(ep.length for ep in episodes),
                    **{f"{name}_rate": counts[name] / len(episodes) for name in OUTCOMES},
                    "optimizer_updates_total": updates, "epsilon_at_step": epsilon,
                    "exploration_rate_since_previous_checkpoint": exploration_rate,
                    "evaluation_episode_seconds": sum(ep.runtime_seconds for ep in episodes),
                })
    finally:
        env.close()
    write_csv(output / "evaluation.csv",
              ("mode", "training_seed", *EPISODE_FIELDS),
              ((config["exploration_mode"], config["training_seed"], *row) for row in rows))
    write_json(output / "evaluation_runtime.json", {
        "evaluation_wall_seconds": perf_counter() - started,
        "training_wall_seconds": metadata["wall_seconds"],
    })
    return metrics


def export_report(output, plan, metrics):
    index = {(row["mode"], row["training_seed"], row["training_steps"]): row for row in metrics}
    pairs, aggregates = [], []
    for step in plan["checkpoint_steps"]:
        for seed in plan["training_seeds"]:
            control, guided = (index[mode, seed, step] for mode in MODES)
            pairs.append({"training_seed": seed, "training_steps": step,
                          **{f"delta_{field}": guided[field] - control[field]
                             for field in ("mean_return", *(f"{name}_rate" for name in OUTCOMES))}})
        for mode in MODES:
            panel = [index[mode, seed, step] for seed in plan["training_seeds"]]
            aggregates.append({
                "mode": mode, "training_steps": step, "training_seed_count": len(panel),
                "training_seed_mean_return_sample_sd": (
                    stdev(row["mean_return"] for row in panel) if len(panel) > 1 else ""
                ),
                **{field: mean(row[field] for row in panel)
                   for field in panel[0] if field not in ("mode", "training_steps", "training_seed")},
            })
    for name, rows in (("metrics.csv", metrics), ("paired_comparison.csv", pairs),
                       ("aggregate.csv", aggregates)):
        write_csv(output / name, list(rows[0]), (row.values() for row in rows))

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True, layout="constrained")
    for mode, color in zip(MODES, ("#245d9c", "#be512a")):
        panel = [row for row in aggregates if row["mode"] == mode]
        x = [row["training_steps"] for row in panel]
        for ax, field in zip(axes, ("mean_return", "epsilon_at_step")):
            ax.plot(x, [row[field] for row in panel], color=color, marker="o", label=mode)
    axes[0].set_ylabel("Mean greedy evaluation return")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Training environment steps", ylabel="Mean realized epsilon", ylim=(0, 1.05))
    axes[1].set_xticks(plan["checkpoint_steps"], [f"{step:,}" for step in plan["checkpoint_steps"]])
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"{plan['phase'].capitalize()} · {len(plan['training_seeds'])} paired training seeds")
    with (output / "learning_curves.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New experiment directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true", help="Run the paired validation sweep")
    mode.add_argument("--smoke", action="store_true", help="65 steps per mode on one paired seed")
    mode.add_argument("--dry-run", action="store_true", help="Print the full plan without training or writing files")
    parser.add_argument("--steps", type=int, default=200_000, help="Environment steps per full run")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    steps, interval = (65, 63) if args.smoke else (args.steps, 50_000)
    plan = {
        "phase": "smoke" if args.smoke else "validation",
        "modes": list(MODES), "ensemble_size": MEMBER_COUNT,
        "training_seeds": [0] if args.smoke else list(TRAINING_SEEDS),
        "training_steps": steps, "checkpoint_interval": interval,
        "checkpoint_steps": sorted(set(range(interval, steps + 1, interval)) | {steps}),
        "evaluation_reset_seeds": list(RESET_SEEDS[:2] if args.smoke else RESET_SEEDS),
        "evaluation_epsilon": 0, "evaluation_policy": "Greedy ensemble mean Q, lowest-index tie break",
        "evaluation_scenario": "standard", "device": "cpu",
        "outcome_order": list(OUTCOMES),
        "outcome_definitions": {
            "landing": "Terminated in bounds, asleep, and without body contact.",
            "crash": "Terminated with lander body contact.",
            "out_of_bounds": "Terminated without body contact, abs(final observation x) >= 1.",
            "timeout": "Truncated without termination.", "unknown": "Any remaining outcome.",
        },
        "baseline_hyperparameters": BASELINE,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if version("gymnasium") != "1.4.0":
        parser.error("Outcome instrumentation requires Gymnasium 1.4.0.")
    args.output.mkdir()
    started = perf_counter()
    source_dir = args.output / "source"
    source_dir.mkdir()
    filenames = ("run_ensemble_comparison.py", "train_ensemble_dqn.py", "train_dqn.py",
                 "evaluate_probly_lcb.py", "observe_uncertainty.py", "run_baseline.py", "README.md")
    estimator_module = sys.modules[type(make_estimator([])).__module__]
    sources = [Path(__file__).with_name(name) for name in filenames]
    sources.append(Path(estimator_module.__file__))
    for path in sources:
        (source_dir / path.name).write_bytes(path.read_bytes())
    plan.update(source_sha256={path.name: digest(path) for path in sources},
                python=sys.version, platform=platform.platform(), command=sys.orig_argv,
                packages={name: version(name) for name in
                          ("gymnasium", "Box2D", "torch", "probly", "numpy", "matplotlib")})
    write_json(args.output / "config.json", plan)
    metrics = []
    for seed in plan["training_seeds"]:
        for treatment in MODES:
            parent = args.output / treatment
            parent.mkdir(exist_ok=True)
            output = parent / f"seed-{seed:04d}-attempt-01"
            run(output, seed=seed, max_steps=steps, mode=treatment, checkpoint_interval=interval)
            metrics.extend(evaluate_run(output, plan))
            print(f"Completed {treatment}, seed {seed}: {steps:,} steps", flush=True)
    export_report(args.output, plan, metrics)
    write_json(args.output / "runtime.json", {"experiment_wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
