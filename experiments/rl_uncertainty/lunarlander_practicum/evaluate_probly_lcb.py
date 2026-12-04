"""Compare two action rules on one frozen LunarLander DQN ensemble."""
import argparse
from dataclasses import asdict, dataclass, fields
import json
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from observe_uncertainty import FrozenDQN, write_csv
from run_baseline import digest, write_json
from summarize_baseline import load_runs

SOURCE = Path(__file__).resolve().parent / "Results/20261128-standard-dqn-confirmation-01"
SEEDS = tuple(range(2100, 2150))
TRAINING_SEEDS = [5, 6, 7, 8, 9]
STEP = 200_000


@dataclass(frozen=True)
class Episode:
    scenario: str
    beta: int
    reset_seed: int
    reward: float
    length: int
    outcome: str
    terminated: bool
    truncated: bool
    body_contact: bool
    out_of_bounds: bool
    sleeping: bool
    disagreeing_actions: int
    disagreement_rate: float
    runtime_seconds: float


def evaluate(env, estimator, scenario, beta, seed):
    started = perf_counter()
    state, _ = env.reset(seed=seed)
    reward_sum, disagreements, length = 0.0, 0, 0
    while True:
        q_mean, q_std = estimator.q_with_uncertainty(state[np.newaxis])
        greedy = int(np.argmax(q_mean[0]))
        penalized = int(np.argmax(q_mean[0] - q_std[0]))
        disagreements += greedy != penalized
        state, reward, terminated, truncated, _ = env.step(greedy if beta == 0 else penalized)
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
    return Episode(scenario, beta, seed, reward_sum, length, outcome, terminated,
                   truncated, collision, outside, sleeping, disagreements,
                   disagreements / length, perf_counter() - started)


def summarize(results, seeds):
    paired, summary = [], []
    for scenario in ("standard", "wind"):
        pairs = [(results[scenario, 0, seed], results[scenario, 1, seed]) for seed in seeds]
        deltas = [treated.reward - control.reward for control, treated in pairs]
        for (control, treated), delta in zip(pairs, deltas):
            paired.append({
                "scenario": scenario, "reset_seed": control.reset_seed,
                **{f"{name}_beta{episode.beta}": getattr(episode, name)
                   for episode in (control, treated)
                   for name in ("reward", "length", "outcome", "disagreement_rate")},
                "reward_delta_beta1_minus_beta0": delta,
            })
        for episodes in zip(*pairs):
            episode_count = len(episodes)
            summary.append({
                "scenario": scenario, "beta": episodes[0].beta, "episode_count": episode_count,
                "mean_reward": mean(ep.reward for ep in episodes),
                "reward_sample_sd": stdev(ep.reward for ep in episodes),
                "mean_paired_reward_delta": mean(deltas),
                "paired_reward_delta_sample_sd": stdev(deltas),
                "mean_length": mean(ep.length for ep in episodes),
                **{f"{outcome}_rate": sum(ep.outcome == outcome for ep in episodes) / episode_count
                   for outcome in ("landing", "crash", "out_of_bounds", "timeout", "unknown")},
                "action_disagreement_rate": (
                    sum(ep.disagreeing_actions for ep in episodes) / sum(ep.length for ep in episodes)
                ),
                "episode_runtime_seconds": sum(ep.runtime_seconds for ep in episodes),
            })
    return paired, summary


def plot(output, paired, summary):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
    for ax, scenario in zip(axes, ("standard", "wind")):
        deltas = [row["reward_delta_beta1_minus_beta0"] for row in paired if row["scenario"] == scenario]
        ax.axhline(0, color="#333333", linewidth=1)
        ax.scatter(range(1, len(deltas) + 1), deltas, color="#126d91", s=22)
        ax.axhline(mean(deltas), color="#a84920", linestyle="--", label="Mean difference")
        ax.set(title=scenario.capitalize(), xlabel="Paired reset seed index")
        ax.legend(loc="best")
    axes[0].set_ylabel("Episode return difference (β=1 − β=0)")
    fig.savefig(output / "paired_returns.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
    for ax, scenario in zip(axes, ("standard", "wind")):
        control, treated = [row for row in summary if row["scenario"] == scenario]
        outcomes = ("landing", "crash", "out_of_bounds", "timeout")
        x = np.arange(len(outcomes))
        for shift, row, color in ((-0.18, control, "#126d91"), (0.18, treated, "#a84920")):
            ax.bar(x + shift, [100 * row[f"{outcome}_rate"] for outcome in outcomes], width=0.36,
                   label=f"β={row['beta']}", color=color)
        ax.set(title=scenario.capitalize(), ylim=(0, 100))
        ax.set_xticks(x, ["Landing", "Crash", "Out of bounds", "Timeout"], rotation=18)
        ax.legend(loc="best")
    axes[0].set_ylabel("Share of evaluated episodes (%)")
    fig.savefig(output / "outcomes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--smoke", action="store_true", help="Use two separate smoke reset seeds")
    args = parser.parse_args()
    args.output.mkdir()
    if version("gymnasium") != "1.4.0":
        raise ValueError("Outcome signals require Gymnasium 1.4.0.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.rl_uncertainty.uncertainty import ensemble

    config = json.loads((SOURCE / "config.json").read_text())
    if config["training_seeds"] != TRAINING_SEEDS or config["training_steps"] != STEP:
        raise ValueError("Unexpected ensemble training configuration.")
    _, runs = load_runs(SOURCE, config)
    members = []
    for seed in TRAINING_SEEDS:
        run_id, run = runs[seed]
        entry = next(item for item in run["checkpoints"] if item["step"] == STEP)
        path = SOURCE / run_id / "checkpoints" / entry["file"]
        members.append({"training_seed": seed, "path": str(path), "sha256": entry["sha256"]})

    seeds = (2098, 2099) if args.smoke else SEEDS
    if set(seeds).intersection(TRAINING_SEEDS + config["evaluation_seeds"] + config["validation_seeds"]):
        raise ValueError("Evaluation seeds overlap a source seed panel.")
    settings = {
        "ensemble_count": 1, "members": members, "checkpoint_training_steps": STEP,
        "smoke": args.smoke, "reset_seeds": seeds, "betas": [0, 1], "epsilon": 0,
        "environment": config["environment"], "episode_limit": config["episode_limit"],
        "wind": config["wind_evaluation"], "device": "cpu", "torch_threads": 1,
        "action_rule": "argmax(Q_mean - beta * Q_std), with lowest-index tie break",
        "action_disagreement": "Compare beta=0 and beta=1 actions on every state of each executed trajectory",
        "outcome_order": [
            "Terminated with body contact (game_over): crash",
            "Terminated with abs(final observation x) >= 1: out_of_bounds",
            "Terminated with lander asleep: landing",
            "Truncated without termination: timeout", "Otherwise: unknown",
        ],
        "packages": {name: version(name) for name in ("gymnasium", "Box2D", "torch", "probly", "numpy", "matplotlib")},
        "platform": platform.platform(), "python": sys.version,
        "estimator_source": str(Path(ensemble.__file__).resolve()),
        "estimator_sha256": digest(Path(ensemble.__file__)),
        "evaluation_source_sha256": digest(Path(__file__)),
    }
    write_json(args.output / "evaluation_config.json", settings)
    torch.set_num_threads(1)
    results = {}
    started = perf_counter()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        estimator = ensemble.EnsembleEstimator([FrozenDQN(member["path"]) for member in members])
        for scenario in ("standard", "wind"):
            env = gym.make(config["environment"], enable_wind=scenario == "wind",
                           max_episode_steps=config["episode_limit"], **config["wind_evaluation"])
            try:
                with (args.output / "episodes.csv").open(
                    "x" if scenario == "standard" else "a", newline=""
                ) as stream:
                    import csv
                    writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(Episode)])
                    if scenario == "standard":
                        writer.writeheader()
                    for index, seed in enumerate(seeds):
                        for beta in ((0, 1) if index % 2 == 0 else (1, 0)):
                            episode = evaluate(env, estimator, scenario, beta, seed)
                            results[scenario, beta, seed] = episode
                            writer.writerow(asdict(episode))
                        stream.flush()
            finally:
                env.close()
            print(f"Finished {scenario}: {len(seeds)} pairs", flush=True)

    elapsed = perf_counter() - started
    if any(digest(Path(member["path"])) != member["sha256"] for member in members):
        raise ValueError("A source checkpoint changed during evaluation.")
    paired, summary = summarize(results, seeds)
    write_csv(args.output / "paired_comparison.csv", list(paired[0]), (row.values() for row in paired))
    write_csv(args.output / "summary.csv", list(summary[0]), (row.values() for row in summary))
    write_json(args.output / "runtime.json", {"evaluation_wall_seconds": elapsed,
               "episode_runtime_seconds": sum(ep.runtime_seconds for ep in results.values())})
    plot(args.output, paired, summary)


if __name__ == "__main__":
    main()
