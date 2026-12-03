"""Normierter Return am Ende je Umgebung der Testreihe: Basis gegen Standard, mit 95-%-Intervall.

Liest die Läufe aus ``results/suite/short`` (wie ``suite.py``), Intervall aus einem Bootstrap über die
Seeds. Glukose ist mit einem Hinweis markiert, weil sie seit T44 nur für „schadet nirgends“ zählt.

    python plot_testreihe.py --seeds $(seq 0 39) --out docs/seite/img/testreihe.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from suite import REFERENCES, SUITE_ENVS, collect, normalize, parse_setup, references

STANDARD = "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
SETUPS = {"ens_switch_prior": ("Basis: ε → UCB + Prior", "#2a78d6"),
          STANDARD: ("Standard: + Dueling, Prioritized Replay, Thompson + UCB, εz-greedy", "#e34948")}
NAMES = {"deepsea15": "Deep Sea 15×15", "mountaincar": "MountainCar", "acrobot": "Acrobot",
         "cartpole": "CartPole", "lunarlander": "LunarLander", "glucose-adolescent1": "Glukose*"}


def mean_interval(x: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(reps)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(40)))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results/suite/short"))
    args = p.parse_args()

    setups = [parse_setup(s) for s in SETUPS]
    data = collect(args.results, setups, SUITE_ENVS, args.seeds)
    refs = references(SUITE_ENVS, args.results)
    fig, ax = plt.subplots(figsize=(8.6, 4.4), facecolor="#fcfcfb")
    y = np.arange(len(SUITE_ENVS))[::-1]
    for i, (name, (label, color)) in enumerate(SETUPS.items()):
        offset = 0.17 if i == 0 else -0.17
        for yy, env in zip(y, SUITE_ENVS):
            v = normalize(np.array(data[name][env]["end"]), refs[env])
            m, lo, hi = mean_interval(v)
            ax.plot([lo, hi], [yy + offset] * 2, color=color, linewidth=2.2, solid_capstyle="round")
            ax.plot(m, yy + offset, "o", color=color, markersize=6, label=label if env == SUITE_ENVS[0] else None)
            ax.annotate(f"{m:.2f}", (hi, yy + offset), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8, color="#52514e")
    ax.set_yticks(y, [NAMES.get(e, e) for e in SUITE_ENVS])
    ax.axvline(0, color="#b9b8b0", linewidth=0.8)
    ax.axvline(1, color="#b9b8b0", linewidth=0.8, linestyle="--")
    ax.set_xlabel("normierter Return am Ende (0 = untere, 1 = obere Referenz)", color="#52514e")
    n = len(data[setups[0].name][SUITE_ENVS[0]]["end"])
    ax.set_title(f"Testreihe · {n} Seeds je Umgebung · Mittel mit 95-%-Intervall", loc="left", fontsize=11,
                 color="#0b0b0b")
    ax.grid(True, axis="x", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor("#fcfcfb")
    only_harm = [NAMES.get(e, e).rstrip("*") for e in SUITE_ENVS if not REFERENCES[e].in_total]
    fig.legend(loc="lower left", bbox_to_anchor=(0.01, 0.055), ncol=1, frameon=False, fontsize=9)
    if only_harm:
        fig.text(0.02, 0.015, f"* {', '.join(only_harm)}: nur für „schadet nirgends“, nicht im Gesamtwert (T44)",
                 ha="left", fontsize=7.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(args.out, dpi=150, facecolor="#fcfcfb")
    print(f"Gespeichert: {args.out}")


if __name__ == "__main__":
    main()
