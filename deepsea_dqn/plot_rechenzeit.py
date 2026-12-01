"""Vergleich bei gleicher Rechenzeit: Anteil gelöster Seeds über die Sekunden pro Lauf.

DQN bekommt etwa die Rechenzeit des Ensembles, entweder mit 6× so vielen Schritten oder mit
6 Updates pro Schritt. Die Zeit eines Messpunkts ist (Schritt / Budget) · Laufzeit, gemittelt
über die Seeds. Gemessen mit 10 Läufen parallel auf einem Mac (CPU, ein Thread pro Lauf).

    python plot_rechenzeit.py --out results/agents/gleiche_rechenzeit/geloest_zeit.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import load

SOLVED = 0.5
BASE = Path("results/agents")
# (Unterordner, Variante, Beschriftung, Farbe, Linienart)
# Reihenfolge so gewählt, dass benachbarte Farben in der Legende gut unterscheidbar sind
# (validate_palette.js); Ensemble und Bootstrapped DQN behalten ihre Farben aus benchmark.py.
SERIES = [
    ("{env}", "dqn", "DQN, normal", "#2a78d6", "--"),
    ("{env}", "boot_prior", "Bootstrapped DQN + Prior", "#e34948", "-"),
    ("gleiche_rechenzeit/{env}_steps6x", "dqn", "DQN, 6× so viele Schritte", "#008300", "-"),
    ("{env}", "ens_switch_prior", "Ensemble ε → UCB + Prior", "#e87ba4", "-"),
    ("gleiche_rechenzeit/{env}_updates6x", "dqn", "DQN, 6 Updates pro Schritt", "#6250d6", "-"),
]


def curve(results: list[dict], variant: str) -> tuple[np.ndarray, np.ndarray, int]:
    rs = [r for r in results if r["variant"] == variant]
    steps = np.array(rs[0]["eval_steps"], float)
    secs = np.mean([r["seconds"] for r in rs])
    share = (np.array([r["eval_returns"] for r in rs]) > SOLVED).mean(0) * 100
    return steps / rs[0]["total_steps"] * secs, share, len(rs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="+", default=["deepsea10", "deepsea15"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    fig, axs = plt.subplots(1, len(args.envs), figsize=(5.4 * len(args.envs), 4.2), squeeze=False, facecolor="#fcfcfb")
    handles = {}
    for ax, env in zip(axs[0], args.envs):
        ends = []
        for sub, variant, label, color, ls in SERIES:
            d = BASE / sub.format(env=env)
            results = load(d)
            if not any(r["variant"] == variant for r in results):
                continue
            x, share, n = curve(results, variant)
            (h,) = ax.plot(x, share, color=color, linewidth=2, marker="o", markersize=4, linestyle=ls)
            handles[label] = h
            ends.append((share[-1], x[-1]))
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        placed: list[float] = []
        for value, xe in sorted(ends):
            y = max(value, placed[-1] + 6) if placed else value
            placed.append(y)
            ax.annotate(f"{value:.0f} %", (xe, value), xytext=(xe + 0.015 * span, y), textcoords="data",
                        va="center", fontsize=8, color="#52514e", annotation_clip=False)
        ax.set_title(f"{env} · {n} Seeds", loc="left", fontsize=11, color="#0b0b0b")
        ax.set_xlabel("Rechenzeit pro Lauf (s)", color="#52514e")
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
