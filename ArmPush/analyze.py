"""Summarise ArmPush runs: learning curves, final success, speed of learning, paired tests.

Usage
    python analyze.py                 # reads results/, writes results/summary.md and plots
    python analyze.py --results other_folder --threshold 0.5

Metrics per run (all from greedy evaluation on the same fixed test layouts)
    final   success rate at the last evaluation
    auc     mean success rate over all evaluations (area under the learning curve;
            rewards learning early as well as learning well) -> primary metric
    steps_to_threshold  first evaluated step with success >= threshold
            (runs that never reach it are counted as the full budget and reported separately)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["dqn", "ens_eps", "ens_ts", "ens_ucb"]
LABELS = {
    "dqn": "DQN",
    "ens_eps": "Ensemble + epsilon (control)",
    "ens_ts": "Ensemble + sampled member (probly)",
    "ens_ucb": "Ensemble + UCB (probly)",
}


def load(results):
    runs = defaultdict(dict)  # (difficulty, variant) -> seed -> curve
    for path in sorted(Path(results).glob("*/*_seed*/eval_curve.csv")):
        if not (path.parent / "model.pt").exists():
            continue  # unfinished run
        variant, seed = path.parent.name.rsplit("_seed", 1)
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        steps = np.array([int(r["step"]) for r in rows])
        sr = np.array([float(r["success_rate"]) for r in rows])
        runs[(path.parent.parent.name, variant)][int(seed)] = (steps, sr)
    return runs


def metrics(steps, sr, threshold):
    hit = np.nonzero(sr >= threshold)[0]
    return dict(
        final=float(sr[-1]),
        auc=float(sr.mean()),
        steps_to_threshold=int(steps[hit[0]]) if len(hit) else int(steps[-1]),
        reached=bool(len(hit)),
    )


def paired_tests(a, b):
    """Paired t-test and Wilcoxon signed-rank test on matched seeds (needs scipy)."""
    try:
        from scipy import stats
    except ModuleNotFoundError:
        return "scipy not installed"
    diff = np.array(a) - np.array(b)
    if len(diff) < 3:
        return f"mean diff {diff.mean():+.3f} (too few seeds for a test)"
    t = stats.ttest_rel(a, b).pvalue
    w = stats.wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
    return f"mean diff {diff.mean():+.3f}, paired t p={t:.3f}, Wilcoxon p={w:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    runs = load(args.results)
    if not runs:
        raise SystemExit(f"No finished runs found under {args.results}")

    lines = [f"# ArmPush results\n", f"Threshold for 'learned': success >= {args.threshold:.0%}.\n"]
    summary = {}
    for diff in sorted({d for d, _ in runs}):
        variants = [v for v in ORDER if (diff, v) in runs]
        lines += [f"\n## Difficulty: {diff}\n",
                  "| Method | Seeds | AUC (primary) | Final success | Seeds reaching threshold | Median steps to threshold |",
                  "|---|---:|---:|---:|---:|---:|"]
        per = {}
        for v in variants:
            m = {s: metrics(*c, args.threshold) for s, c in runs[(diff, v)].items()}
            per[v] = m
            auc = np.array([x["auc"] for x in m.values()])
            fin = np.array([x["final"] for x in m.values()])
            reached = sum(x["reached"] for x in m.values())
            med = np.median([x["steps_to_threshold"] for x in m.values()])
            lines.append(f"| {LABELS[v]} | {len(m)} | {auc.mean():.3f} ± {auc.std(ddof=1) if len(auc) > 1 else 0:.3f} "
                         f"| {fin.mean():.3f} | {reached}/{len(m)} | {med:,.0f} |")
            summary[f"{diff}/{v}"] = dict(per_seed=m, auc_mean=float(auc.mean()), final_mean=float(fin.mean()),
                                          reached=reached, n=len(m))
        lines.append("\n± is the SD across training seeds. Paired comparisons on matched seeds:\n")
        pairs = [(v, ref) for v in ("ens_ts", "ens_ucb") for ref in ("ens_eps", "dqn")] + [("ens_eps", "dqn")]
        for v, ref in pairs:
            if v not in per or ref not in per:
                continue
            common = sorted(set(per[v]) & set(per[ref]))
            for key in ("auc", "final"):
                res = paired_tests([per[v][s][key] for s in common], [per[ref][s][key] for s in common])
                lines.append(f"- {LABELS[v]} vs {LABELS[ref]}, {key}, n={len(common)}: {res}")
        plot(args.results / f"learning_curves_{diff}.png", diff, {v: runs[(diff, v)] for v in variants})
        lines.append(f"\n![learning curves](learning_curves_{diff}.png)\n")

    lines.append("\nComparing a probly method with the ensemble + epsilon control isolates the use of "
                 "uncertainty; comparing with DQN also includes the effect of training five networks.\n")
    (args.results / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def plot(path, diff, curves):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    colors = {"dqn": "#555555", "ens_eps": "#1f77b4", "ens_ts": "#d62728", "ens_ucb": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for v, seeds in curves.items():
        length = min(len(s) for s, _ in seeds.values())
        steps = next(iter(seeds.values()))[0][:length]
        mat = np.stack([sr[:length] for _, sr in seeds.values()])
        mean = mat.mean(0)
        se = mat.std(0, ddof=1) / np.sqrt(len(mat)) if len(mat) > 1 else np.zeros_like(mean)
        ax.plot(steps, mean, color=colors[v], label=f"{LABELS[v]} (n={len(mat)})")
        ax.fill_between(steps, mean - se, mean + se, color=colors[v], alpha=0.15)
    ax.set(xlabel="Environment steps", ylabel="Greedy success rate", title=f"ArmPush ({diff})", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
