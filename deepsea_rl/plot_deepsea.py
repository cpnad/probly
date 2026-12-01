"""Anteil gelöster Seeds über die Umgebungsschritte, für Deep-Sea-Ergebnisse aus benchmark.py.

Ein Seed gilt als gelöst, wenn der Return ohne Zufall über 0.5 liegt (optimal sind 0.99).

    python plot_deepsea.py results/agents/deepsea10 results/agents/deepsea15 --out results/agents/geloest.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents import VARIANTS
from benchmark import COLORS, LABELS, load

SOLVED = 0.5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    fig, axs = plt.subplots(1, len(args.dirs), figsize=(5.4 * len(args.dirs), 4.2), squeeze=False, facecolor="#fcfcfb")
    handles = {}
    for ax, d in zip(axs[0], args.dirs):
        results = load(d)
        env = results[0]["env"]
        ends: list[tuple[float, float]] = []
        for v in VARIANTS:
            rs = [r for r in results if r["variant"] == v]
            if not rs:
                continue
            x = np.array(rs[0]["eval_steps"])
            share = (np.array([r["eval_returns"] for r in rs]) > SOLVED).mean(0) * 100
            (h,) = ax.plot(x, share, color=COLORS[v], linewidth=2, marker="o", markersize=4,
                           linestyle="--" if v == "dqn" else "-")
            ends.append((share[-1], x[-1]))
            handles[LABELS[v]] = h
        # Endwerte beschriften, nahe Werte auseinanderschieben (mindestens 6 Prozentpunkte)
        placed: list[float] = []
        for value, xe in sorted(ends):
            y = max(value, placed[-1] + 6) if placed else value
            placed.append(y)
            ax.annotate(f"{value:.0f} %", (xe, value), xytext=(xe, y), textcoords="data", va="center",
                        fontsize=8, color="#52514e", annotation_clip=False,
                        xycoords="data").set_position((xe + 0.015 * (ax.get_xlim()[1] - ax.get_xlim()[0]), y))
        ax.set_title(f"{env} · {len(rs)} Seeds", loc="left", fontsize=11, color="#0b0b0b")
        ax.set_xlabel("Umgebungsschritte", color="#52514e")
        ax.set_ylabel("gelöste Seeds (%)", color="#52514e")
        ax.set_ylim(-3, 105)
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(args.out, dpi=150, facecolor="#fcfcfb")
    print(f"Gespeichert: {args.out}")


if __name__ == "__main__":
    main()
