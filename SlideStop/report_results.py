"""Summarize independent training seeds; never treat 90 episodes as 90 training runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    variants = ["dqn", "ens_eps", "ens_ucb"]
    labels = ["DQN", "Probly ensemble + epsilon", "Probly ensemble + UCB switch"]
    colors = ["#64748b", "#0ea5e9", "#e87924"]
    summaries, all_rows, decisions = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for j, variant in enumerate(variants):
        seed_means, win_rates, curves, times = [], [], [], []
        for seed in [7, 17, 27]:
            run = RESULTS / f"batch_{variant}_{seed}" / f"{variant}_seed{seed}"
            rows = read(run / "evaluation.csv")
            all_rows.extend(rows)
            rewards = np.array([float(r["reward"]) for r in rows])
            seed_means.append(rewards.mean())
            win_rates.append((rewards > 0).mean())
            cfg = json.loads((run / "config.json").read_text())
            times.append(cfg["train_seconds"])
            train = read(run / "training.csv")
            x = np.array([int(r["step"]) for r in train])
            y = np.array([float(r["reward"]) for r in train])
            # Fixed 20-episode smoothing, only completed windows.
            if len(y) >= 20:
                axes[0].plot(
                    x[19:],
                    np.convolve(y, np.ones(20) / 20, "valid"),
                    color=colors[j],
                    alpha=0.3,
                    label=labels[j] if seed == 7 else None,
                )
            if variant == "ens_ucb":
                ds = read(run / "decisions.csv")
                for d in ds:
                    d["seed"] = seed
                decisions.extend(ds)
        axes[1].bar(j, np.mean(seed_means), color=colors[j], alpha=0.65)
        axes[1].scatter(
            np.full(3, j) + np.array([-0.12, 0, 0.12]), seed_means, color=colors[j], edgecolors="black", zorder=3
        )
        summaries.append(
            dict(
                variant=variant,
                seed_means=list(map(float, seed_means)),
                mean=float(np.mean(seed_means)),
                sd_across_training_seeds=float(np.std(seed_means, ddof=1)),
                win_rate=float(np.mean(win_rates)),
                total_training_seconds=float(sum(times)),
            )
        )
    random_rows = read(RESULTS / "batch_dqn_7" / "evaluation_all.csv")
    random_rewards = [float(r["reward"]) for r in random_rows if r["policy"] == "random"]
    random_mean = float(np.mean(random_rewards))
    axes[1].axhline(random_mean, color="#9333ea", ls="--", label=f"Random: {random_mean:.2f}")
    axes[0].set(
        title="Training returns (exploratory policies)",
        xlabel="Physical shots",
        ylabel="20-episode mean score",
        ylim=(-3, 3),
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].set(
        title="Held-out greedy evaluation",
        ylabel="Mean final score",
        xticks=range(3),
        xticklabels=["DQN", "Ensemble / eps", "Ensemble / UCB"],
        ylim=(-3, 3),
    )
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("3v3 physical sliding | 3 training seeds | 30 shared test scenarios")
    fig.savefig(RESULTS / "comparison.png", dpi=180)
    active = [d for d in decisions if int(d["ucb"])]
    changed = sum(int(d["changed_by_ucb"]) for d in active)
    audit = dict(
        ucb_decisions=len(active), changed_from_mean_q=changed, changed_fraction=changed / len(active) if active else 0
    )
    audit_fig, audit_axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for seed in [7, 17, 27]:
        ds = [d for d in decisions if d["seed"] == seed]
        xs = np.array([int(d["step"]) for d in ds])
        sig = np.array([float(d["sigma"]) for d in ds])
        changed_series = np.array([int(d["changed_by_ucb"]) for d in ds])
        audit_axes[0].plot(xs[49:], np.convolve(sig, np.ones(50) / 50, "valid"), label=f"Seed {seed}")
        audit_axes[1].plot(xs[49:], np.convolve(changed_series, np.ones(50) / 50, "valid"), label=f"Seed {seed}")
    for ax in audit_axes:
        ax.axvline(xs[-1] * 0.3, color="black", ls="--", alpha=0.5, label="UCB starts")
        ax.set_xlabel("Physical shots")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    audit_axes[0].set(title="Uncertainty of chosen actions", ylabel="Q standard deviation (50-shot mean)")
    audit_axes[1].set(
        title="Actions changed by the uncertainty bonus", ylabel="Fraction different from mean-Q argmax", ylim=(0, 1)
    )
    audit_fig.savefig(RESULTS / "uncertainty.png", dpi=180)
    output = dict(variants=summaries, random_mean=random_mean, ucb_audit=audit)
    (RESULTS / "summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    with (RESULTS / "evaluation_all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    lines = [
        "# 3v3 probly Training Results",
        "",
        "Each method was trained with 3 independent seeds (7, 17, 27), using 1,200 physical shots per run. Each model was evaluated on the same 30 unseen initial layouts using greedy action selection based on mean Q-values. The UCB bonus was used only for exploration during training.",
        "",
        "| Method | Mean scores for seeds 7 / 17 / 27 | Overall mean | Standard deviation across training seeds | Win rate |",
        "|---|---|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['variant']} | "
            + " / ".join(f"{v:.3f}" for v in s["seed_means"])
            + f" | {s['mean']:.3f} | {s['sd_across_training_seeds']:.3f} | {s['win_rate']:.1%} |"
        )
    means = {s["variant"]: s["mean"] for s in summaries}
    lines += [
        "",
        f"Random policy using the same 45 actions: mean score {random_mean:.3f} (30 test layouts, counted only once).",
        "",
        f"Mean score differences in this experiment: UCB - Ensemble/epsilon = {means['ens_ucb'] - means['ens_eps']:+.3f}; UCB - plain DQN = {means['ens_ucb'] - means['dqn']:+.3f}. These are descriptive results from a small sample, not conclusions about statistical significance.",
        "",
        f"UCB action audit: of {len(active)} UCB decisions, {changed} selected an action different from the mean-Q argmax ({audit['changed_fraction']:.1%}). This demonstrates that uncertainty changed behavior; it does not establish that these changes improved performance.",
        "",
        "![Training and evaluation](results/comparison.png)",
        "",
        "![Uncertainty in action selection](results/uncertainty.png)",
        "",
        "## Interpretation and limitations",
        "",
        "- Reward is the blue score minus the grey score, ranging from -3 to +3. A win is defined as a final reward > 0.",
        "- Each method has only 3 independent training runs. The 30 shared test scenarios support paired comparisons; they are not 30 independent training repetitions and do not by themselves establish statistical significance.",
        "- Training curves include exploration and are not directly equivalent to greedy evaluation scores.",
        "- The environment consists of three actively launched blue pucks and three grey pucks initially at rest. It is not two-agent self-play. Physics parameters are fixed, while grey starting layouts are randomized.",
        "- The ensemble has 5 members, so its neural-network computation cost exceeds that of a single-network DQN despite equal environment interaction budgets. Timings from concurrent runs are not a strict equal-compute benchmark.",
        "- The 45 discrete actions introduce control quantization error. This experiment does not demonstrate an advantage over continuous-action PPO.",
        "- This is a pilot experiment without randomized prior functions or hyperparameter search. Any apparent advantage requires confirmation with more independent seeds and longer training.",
        "",
        "## Files",
        "",
        "- `results/summary.json`: machine-readable summary.",
        "- `results/evaluation_all.csv`: 270 individual evaluation episode records.",
        "- `results/batch_*/<variant>_seed*/model.pt`: 9 trained model checkpoints.",
        "- `training.csv`, `evaluation.csv`, and `config.json` in each run directory: training records, evaluation records, and configuration.",
        "- `decisions.csv` in each UCB run directory: selected actions, mean Q-values, uncertainty, and whether UCB changed the greedy action.",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
