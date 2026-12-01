"""Vergleicht die vier Varianten auf Deep Sea mit denselben Seeds und gleichem Budget.

Gehört zum ursprünglichen Versuch (`deepsea_agents.py`); für den Variantenvergleich
mit dem Hauptagenten siehe `benchmark.py` und `plot_deepsea.py`.

Speichert zwei PNGs in --out:
    lernkurven_size<N>.png   Return ohne Zufall und kumulative Zieltreffer über die Episoden
    heatmaps_size<N>.png     Besuche während des Trainings und sigma nach dem Training

Beispiele:
    python compare.py                                  # size 10, 1000 Episoden, Seeds 0 1 2
    python compare.py --size 15 --episodes 2000 --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from deepsea_agents import VARIANTS, Config, Result, train

LABELS = {
    "dqn_eps": "DQN, ε-greedy",
    "ens_eps": "Ensemble, ε-greedy",
    "ens_ucb": "Ensemble, UCB",
    "ens_switch": "Ensemble, ε → UCB",
}
COLORS = {"dqn_eps": "#2a78d6", "ens_eps": "#eb6834", "ens_ucb": "#1baf7a", "ens_switch": "#eda100"}
INK, INK_2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fbe3d6", "#f4a37f", "#eb6834", "#b8461a", "#7a2a0b"])


def _run(job: tuple[str, int, Config]) -> Result:
    return train(*job)


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def summary(results: list[Result], cfg: Config) -> str:
    lines = [
        f"{'Variante':<20} | {'gelöst':>6} | {'Ziel gefunden':>13} | {'erster Treffer':>14} | {'Treffer gesamt':>14}",
        "-" * 79,
    ]
    for v in VARIANTS:
        rs = [r for r in results if r.variant == v]
        if not rs:
            continue
        solved = sum(r.final_return > 0.98 for r in rs)
        firsts = [r.first_hit for r in rs if r.first_hit is not None]
        first = f"Ep. {int(np.median(firsts))}" if firsts else "-"
        hits = int(np.mean([len(r.hit_episodes) for r in rs]))
        n = len(rs)
        lines.append(
            f"{LABELS[v]:<20} | {solved:>2}/{n:<3} | {len(firsts):>6}/{n:<6} | {first:>14} | {hits:>9} (Ø)"
        )
    lines += [
        "",
        "gelöst          = Return 0.99 ohne Zufall am Ende des Trainings",
        "Ziel gefunden   = Belohnung +1 mindestens einmal im Training",
        "erster Treffer  = Median über die Seeds, die das Ziel gefunden haben",
        "Treffer gesamt  = Trainingsepisoden mit +1, Mittel über die Seeds",
    ]
    return "\n".join(lines)


def plot_curves(results: list[Result], cfg: Config, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=SURFACE)
    seeds = sorted({r.seed for r in results})
    episodes = np.arange(1, cfg.episodes + 1)

    for v in VARIANTS:
        rs = [r for r in results if r.variant == v]
        if not rs:
            continue
        x = np.array(rs[0].eval_episodes)
        y = np.mean([r.eval_returns for r in rs], axis=0)
        ax1.plot(x, y, color=COLORS[v], linewidth=2, label=LABELS[v])

        hits = np.zeros((len(rs), cfg.episodes))
        for i, r in enumerate(rs):
            hits[i, r.hit_episodes] = 1
        ax2.plot(episodes, hits.cumsum(axis=1).mean(axis=0), color=COLORS[v], linewidth=2, label=LABELS[v])

    if cfg.switch_episode < cfg.episodes:
        for ax in (ax1, ax2):
            ax.axvline(cfg.switch_episode, color=AXIS, linewidth=1, linestyle="--")
            ax.annotate("Umschalten ε → UCB", (cfg.switch_episode, 1), xycoords=("data", "axes fraction"),
                        xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK_2)

    ax1.set_title("Return ohne Zufall (Mittel über Seeds)", loc="left", color=INK, fontsize=11)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Return")
    ax1.set_ylim(-0.05, 1.05)
    ax2.set_title("Zieltreffer im Training, kumulativ (Mittel über Seeds)", loc="left", color=INK, fontsize=11)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Episoden mit +1")
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xlim(0, cfg.episodes)
    ax2.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Deep Sea {cfg.size}×{cfg.size}, {cfg.episodes} Episoden, Seeds {seeds}, K={cfg.num_members}, "
                 f"β={cfg.beta}", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_heatmaps(results: list[Result], cfg: Config, path: Path) -> None:
    variants = [v for v in VARIANTS if any(r.variant == v for r in results)]
    fig, axs = plt.subplots(2, len(variants), figsize=(3.4 * len(variants), 7), facecolor=SURFACE, squeeze=False)

    visits = {v: np.mean([r.visits for r in results if r.variant == v], axis=0) for v in variants}
    # np.mean statt nanmean: unerreichbare Felder sind in jedem Lauf NaN und bleiben es
    sigmas = {v: np.mean([r.sigma for r in results if r.variant == v], axis=0) if v != "dqn_eps" else None
              for v in variants}
    vmax_visits = max(v.max() for v in visits.values())
    sig_vals = np.concatenate([s[~np.isnan(s)] for s in sigmas.values() if s is not None]) if variants else []
    sig_max = float(np.max(sig_vals)) if len(sig_vals) else 1.0

    unreachable = np.triu(np.ones((cfg.size, cfg.size), dtype=bool), k=1)
    for j, v in enumerate(variants):
        ax = axs[0, j]
        data = np.ma.masked_where(unreachable | (visits[v] <= 0), visits[v])
        im_v = ax.imshow(data, cmap=BLUES, norm=LogNorm(vmin=1, vmax=vmax_visits))
        ax.set_title(LABELS[v], color=INK, fontsize=10)

        ax = axs[1, j]
        if sigmas[v] is None:
            ax.text(0.5, 0.5, "kein σ\n(nur 1 Netz)", ha="center", va="center", color=INK_2, transform=ax.transAxes)
        else:
            im_s = ax.imshow(np.ma.masked_invalid(sigmas[v]), cmap=ORANGES, vmin=0, vmax=sig_max)

    for ax in axs.flat:
        ax.set_facecolor("#f1f0ec")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0, 0].set_ylabel("Besuche im Training\n(Zeile = Tiefe)", color=INK_2)
    axs[1, 0].set_ylabel("σ nach dem Training", color=INK_2)
    fig.colorbar(im_v, ax=axs[0, :].tolist(), label="Besuche (log)", shrink=0.85)
    if any(s is not None for s in sigmas.values()):
        fig.colorbar(im_s, ax=axs[1, :].tolist(), label="σ", shrink=0.85)
    fig.suptitle(f"Deep Sea {cfg.size}×{cfg.size}: Start oben links, Ziel unten rechts; grau = nie besucht/unerreichbar\nBesuche: Ø über Seeds · σ: Std. über Mitglieder, Ø über Aktionen",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=None)
    for f in fields(Config):  # jede Einstellung aus Config ist auch eine Option, z.B. --beta 3
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = parser.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})

    jobs = [(v, s, cfg) for v in args.variants for s in args.seeds]
    print(f"{len(jobs)} Läufe: {len(args.variants)} Varianten × {len(args.seeds)} Seeds, "
          f"size={cfg.size}, {cfg.episodes} Episoden ...")
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_run, jobs))
    print(f"fertig in {time.perf_counter() - start:.0f}s\n")
    print(summary(results, cfg))

    args.out.mkdir(parents=True, exist_ok=True)
    curves = args.out / f"lernkurven_size{cfg.size}.png"
    heat = args.out / f"heatmaps_size{cfg.size}.png"
    plot_curves(results, cfg, curves)
    plot_heatmaps(results, cfg, heat)
    print(f"\nGespeichert: {curves}\n             {heat}")


if __name__ == "__main__":
    main()
