# ruff: noqa: INP001  # standalone script, not a package
"""Make the two README charts from the replication's results.json.

Run from the repository root: ``python BallCatch/docs/make_readme_charts.py``.
The PNGs are written to ``BallCatch/docs/images/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
res = json.loads((root / "results/02_ucb_exploration_replication/results.json").read_text())
out = root / "docs/images"
out.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
ID_COLOR, OOD_COLOR = "#257de0", "#f47230"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)

# Chart 1: catch rate per arm, familiar (ID) vs unfamiliar (OOD) physics.
arms = ["A", "B", "C", "D"]
names = ["A\nDQN", "B\nensemble + ε", "C\nensemble + UCB", "D\nensemble greedy"]
id_vals = [res["per_arm"][a]["ID"] for a in arms]
ood_vals = [res["per_arm"][a]["OOD"] for a in arms]

fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
w = 0.36
xs = range(len(arms))
b1 = ax.bar([x - w / 2 - 0.01 for x in xs], id_vals, w, color=ID_COLOR, label="Familiar physics (ID)")
b2 = ax.bar([x + w / 2 + 0.01 for x in xs], ood_vals, w, color=OOD_COLOR, label="Unfamiliar physics (OOD)")
for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10, color=TEXT)
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Test catch rate (%)")
ax.set_xticks(list(xs), names)
ax.tick_params(axis="both", length=0)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
ax.set_title(
    "Catch rate per agent: mean of 10 seeds, 2,000 test throws",
    loc="left",
    fontsize=12,
    color=TEXT,
    pad=20,
)
fig.tight_layout()
fig.savefig(out / "catch_rate_per_arm.png", facecolor="white")
plt.close(fig)

# Chart 2: C - B per seed.
h2 = res["primary"]["H2"]
seeds, diffs = h2["seeds"], h2["per_seed"]
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
bars = ax.bar(range(len(seeds)), diffs, 0.6, color=ID_COLOR)
ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=10, color=TEXT)
ax.axhline(0, color=TEXT, linewidth=1)
ax.axhline(h2["mean"], color=TEXT2, linewidth=1, linestyle="--")
ax.text(
    len(seeds) - 0.6,
    h2["mean"],
    f"mean\n{h2['mean']:+.1f}",
    ha="left",
    va="center",
    fontsize=10,
    color=TEXT2,
)
ax.set_xticks(range(len(seeds)), [str(s) for s in seeds], rotation=45, ha="right")
ax.set_xlabel("Seed")
ax.set_ylabel("C - B (percentage points)")
ax.set_ylim(min(0, *diffs), max(diffs) + 1.2)
ax.set_xlim(-0.6, len(seeds) + 0.2)
ax.tick_params(axis="both", length=0)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_title(
    "UCB (C) minus ε-greedy (B), per seed: above zero in all 10",
    loc="left",
    fontsize=12,
    color=TEXT,
)
fig.tight_layout()
fig.savefig(out / "ucb_minus_epsilon_per_seed.png", facecolor="white")
plt.close(fig)
