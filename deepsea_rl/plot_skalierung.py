"""T12: Skalierung auf Deep Sea. Gelöste Seeds und Schritte bis zur Lösung gegen die Größe N.

Liest die Läufe aus ``run_t12.sh`` (``results/skalierung/deepsea<N>/<variante>_seed<s>.json``) und
schreibt eine Abbildung mit zwei Teilen und einen Bericht:

- links: Anteil der Seeds, die am Ende gelöst sind (letzte Bewertung), mit 95-%-Intervall (Wilson)
- rechts: Schritte, bis die Hälfte der Seeds das Ziel zum ersten Mal gefunden hat (logarithmisch);
  fehlt der Punkt, hat bis zum Ende des Budgets nicht die Hälfte gelöst

Vorsicht beim rechten Teil: Die ε-Phase ist ein fester Anteil des Budgets (``switch_frac`` = 30 %), und
das lange Budget wächst mit N (30k, 60k, 100k, 150k). Standard und Basis finden das Ziel meist kurz nach
dem Wechsel zu UCB, die Schritte bis zur Lösung zeigen also zum Teil nur den Wechselzeitpunkt. Die
Hauptzahl ist der Anteil gelöster Seeds am Ende.

Im Bericht stehen dazu je N der Fisher-Test Standard gegen Basis und der Median der ersten Lösung.

    python plot_skalierung.py --out docs/seite/img/skalierung.png
    python plot_skalierung.py --results results/skalierung_fest --name summary_t49 \
        --wechsel "nach 5.000 Schritten" --out docs/seite/img/skalierung_fest.png   # T49
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact

SOLVED = 0.5  # Return 1 minus kleine Bewegungskosten, wenn das Ziel erreicht wird
# Reihenfolge = Legende; Farben wie in plot_testreihe.py, DQN in Aqua; Marker als zweite Kodierung
SERIES = {
    "ens_rainbow": ("Standard", "#e34948", "o"),
    "ens_switch_prior": ("Basis: ε → UCB + Prior", "#2a78d6", "s"),
    "dqn": ("DQN", "#1baf7a", "^"),
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def load(root: Path, n: int, variant: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((root / f"deepsea{n}").glob(f"{variant}_seed*.json"))]


def first_solved(run: dict) -> float:
    hits = [s for s, r in zip(run["eval_steps"], run["eval_returns"], strict=True) if r > SOLVED]
    return float(hits[0]) if hits else math.inf


def solved_at_end(run: dict) -> bool:
    return run["eval_returns"][-1] > SOLVED


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def half_solved_step(runs: list[dict]) -> float:
    """Schritt, ab dem mindestens die Hälfte der Seeds das Ziel einmal gefunden hat (inf, wenn nie)."""
    steps = sorted(first_solved(r) for r in runs)
    k = math.ceil(len(steps) / 2)
    return steps[k - 1] if steps else math.inf


def report(root: Path, sizes: list[int]) -> str:
    lines = ["Deep Sea, langes Budget: am Ende gelöst, Median der ersten Lösung (inf = nie),",
             "Schritte bis die Hälfte gelöst hat; Fisher-Test Standard gegen Basis (zweiseitig)", ""]
    for n in sizes:
        rows = {v: load(root, n, v) for v in SERIES}
        if not any(rows.values()):
            continue
        budget = next(r["total_steps"] for rs in rows.values() for r in rs)
        lines.append(f"deepsea{n} (Budget {budget:,})".replace(",", "."))
        for v, rs in rows.items():
            if not rs:
                continue
            k = sum(solved_at_end(r) for r in rs)
            med = np.median([first_solved(r) for r in rs])
            lines.append(f"  {SERIES[v][0]:24} {k:>2}/{len(rs):<2}  erste Lösung (Median) {med:>9.0f}"
                         f"  Hälfte gelöst bei {half_solved_step(rs):>9.0f}")
        a, b = rows["ens_rainbow"], rows["ens_switch_prior"]
        if a and b:
            ka, kb = sum(map(solved_at_end, a)), sum(map(solved_at_end, b))
            p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
            lines.append(f"  Standard gegen Basis: p = {p:.3f}")
        lines.append("")
    return "\n".join(lines)


def plot(root: Path, sizes: list[int], out: Path, switch: str = "nach 30 % des Budgets") -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    ends: dict[tuple[int, float], list[str]] = {}  # Endpunkte rechts; gleiche Punkte teilen eine Beschriftung
    for v, (label, color, marker) in SERIES.items():
        xs, frac, lo, hi, half_x, half_y = [], [], [], [], [], []
        for n in sizes:
            rs = load(root, n, v)
            if not rs:
                continue
            k = sum(solved_at_end(r) for r in rs)
            a, b = wilson(k, len(rs))
            xs.append(n)
            frac.append(k / len(rs))
            lo.append(a)
            hi.append(b)
            step = half_solved_step(rs)
            if math.isfinite(step):
                half_x.append(n)
                half_y.append(step)
        if not xs:
            continue
        style = {"color": color, "linewidth": 2, "marker": marker, "markersize": 8,
                 "markeredgecolor": SURFACE, "markeredgewidth": 2}
        left.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0)
        left.plot(xs, frac, label=label, **style)
        left.annotate(label.split(":")[0], (xs[-1], frac[-1]), xytext=(8, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK)
        if half_x:
            right.plot(half_x, half_y, **style)
            ends.setdefault((half_x[-1], half_y[-1]), []).append(label.split(":")[0])
    placed = sorted(ends.items(), key=lambda e: e[0][1])
    for i, ((x, y), names) in enumerate(placed):
        dy = 0
        if len(placed) > 1:  # dicht beieinander (unter 25 % Abstand): nach unten und oben schieben
            near_lo = i > 0 and placed[i - 1][0][0] == x and y / placed[i - 1][0][1] < 1.25
            near_hi = i + 1 < len(placed) and placed[i + 1][0][0] == x and placed[i + 1][0][1] / y < 1.25
            dy = 6 if near_lo else -6 if near_hi else 0
        right.annotate(", ".join(names), (x, y), xytext=(8, dy), textcoords="offset points", va="center",
                       fontsize=9, color=INK)
    left.set_ylim(-0.03, 1.03)
    left.set_ylabel("Anteil der Seeds gelöst (Ende)", color=MUTED)
    left.set_title("Am Ende gelöst, mit 95-%-Intervall", loc="left", fontsize=11, color=INK)
    right.set_yscale("log")
    right.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    right.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    right.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([2500, 5000, 10000, 20000, 50000, 100000]))
    right.set_ylabel("Schritte, bis die Hälfte gelöst hat", color=MUTED)
    right.set_title(f"Wie schnell? (Wechsel zu UCB {switch})", loc="left", fontsize=11, color=INK)
    for ax in (left, right):
        ax.set_xticks(sizes, [f"{n}×{n}" for n in sizes])
        ax.set_xlim(sizes[0] - 1.5, sizes[-1] + 4.5)  # Platz für die Beschriftung am Linienende
        ax.set_xlabel("Deep-Sea-Größe N", color=MUTED)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=150, facecolor=SURFACE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results/skalierung"))
    p.add_argument("--sizes", nargs="+", type=int, default=[10, 15, 20, 25])
    p.add_argument("--out", type=Path, default=None, help="Abbildung (PNG); ohne nur der Bericht")
    p.add_argument("--name", default="summary_t12", help="Dateiname des Berichts im Ergebnisordner")
    p.add_argument("--wechsel", default="nach 30 % des Budgets", help="Beschriftung des Wechsels im rechten Teil")
    args = p.parse_args()
    text = report(args.results, args.sizes)
    print(text)
    (args.results / f"{args.name}.txt").write_text(text + "\n")
    if args.out:
        plot(args.results, args.sizes, args.out, args.wechsel)
        print(f"Gespeichert: {args.out}")


if __name__ == "__main__":
    main()
