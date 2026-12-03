"""Vergleicht Varianten über mehrere Umgebungen, Seeds und Budgets.

Jeder Lauf wird sofort als JSON gespeichert. Ein abgebrochener Benchmark macht beim
nächsten Start dort weiter (fertige Läufe werden übersprungen, außer mit --force).

Beispiele:
    python benchmark.py --envs deepsea10 cartpole --budget smoke
    python benchmark.py --envs deepsea15 --variants dqn boot_prior ens_switch ens_switch_prior --seeds 0 1 2 3 4 --budget long
    python benchmark.py --envs lunarlander --steps 100000 --beta 3
    python benchmark.py --plot-only --out results/benchmark/short
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path

import numpy as np

from agents import VARIANTS, AgentConfig, make_config, run
from envs import ENVS

DEFAULT_VARIANTS = ["dqn", "boot_prior", "ens_switch", "ens_switch_prior"]
LABELS = {
    "dqn": "DQN ε-greedy",
    "ens_eps": "Ensemble ε-greedy",
    "ens_ucb": "Ensemble UCB",
    "ens_switch": "Ensemble ε → UCB",
    "ens_switch_prior": "Ensemble ε → UCB + Prior",
    "ens_ucb_prior": "Ensemble UCB + Prior",
    "boot": "Bootstrapped DQN",
    "boot_prior": "Bootstrapped DQN + Prior",
    "drop_ucb": "MC-Dropout UCB",
    "drop_switch": "MC-Dropout ε → UCB",
    "ens_eps_prior": "Ensemble ε-greedy + Prior",
    "sub_switch_prior": "Subensemble ε → UCB + Prior",
    "ens_rainbow": "Ensemble ε → UCB + Prior + Rainbow-Bausteine",
}
# feste Farbe je Variante (validierte kategoriale Palette, Reihenfolge = Slots 1-8, dann zwei Zusatzfarben)
COLORS = dict(zip(VARIANTS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                             "#7a5c3e", "#5f6b73", "#b8860b", "#4b8f8c", "#9b4f96"]))


def _parse_bool(text: str) -> bool:
    if text.lower() in ("1", "true", "ja", "yes"):
        return True
    if text.lower() in ("0", "false", "nein", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Wahrheitswert erwartet (1/0, true/false), nicht {text!r}")


def _job(args: tuple[str, str, int, AgentConfig, str]) -> str:
    env, variant, seed, cfg, path = args
    result = run(env, variant, seed, cfg)
    Path(path).write_text(json.dumps(result.to_dict()))
    return path


def load(out: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(out.glob("*/*.json"))]


def summary(results: list[dict]) -> str:
    lines = [f"{'Umgebung':<20} {'Variante':<26} {'Seeds':>5} {'Ende (ohne Zufall)':>20} {'Ø Kurve':>9} {'Zeit/Lauf':>10}",
             "-" * 96]
    for env in sorted({r["env"] for r in results}):
        for v in VARIANTS:
            rs = [r for r in results if r["env"] == env and r["variant"] == v]
            if not rs:
                continue
            final = np.array([r["eval_returns"][-1] for r in rs])
            auc = np.mean([np.mean(r["eval_returns"]) for r in rs])
            secs = np.mean([r["seconds"] for r in rs])
            lines.append(f"{env:<20} {LABELS[v]:<26} {len(rs):>5} {final.mean():>11.2f} ± {final.std():<6.2f} "
                         f"{auc:>9.2f} {secs:>9.0f}s")
        lines.append("")
    lines.append("Ende = Return ohne Zufall am Schluss (Mittel ± Std. über Seeds); Ø Kurve = Mittel über alle Messpunkte")
    return "\n".join(lines)


def plot(results: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    envs = sorted({r["env"] for r in results})
    cols = min(3, len(envs))
    rows = int(np.ceil(len(envs) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(max(5.2 * cols, 7.0), 3.8 * rows + (0.6 if cols == 1 else 0)),
                            squeeze=False, facecolor="#fcfcfb")
    for ax, env in zip(axs.flat, envs):
        for v in VARIANTS:
            rs = [r for r in results if r["env"] == env and r["variant"] == v]
            if not rs:
                continue
            x = np.array(rs[0]["eval_steps"])
            y = np.array([r["eval_returns"] for r in rs])
            mean, sd = y.mean(0), y.std(0)
            ax.plot(x, mean, color=COLORS[v], linewidth=2, label=f"{LABELS[v]} (n={len(rs)})")
            lo, hi = np.maximum(mean - sd, y.min(0)), np.minimum(mean + sd, y.max(0))  # nie über beobachtete Werte hinaus
            ax.fill_between(x, lo, hi, color=COLORS[v], alpha=0.12, linewidth=0)
        ax.set_title(env, loc="left", fontsize=11, color="#0b0b0b")
        ax.set_xlabel("Umgebungsschritte", color="#52514e")
        ax.set_ylabel("Return ohne Zufall", color="#52514e")
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    for ax in list(axs.flat)[len(envs):]:
        ax.axis("off")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    by_label = {}
    for ax in axs.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(l.split(" (n=")[0], h)
    ncol = min(3 if cols > 1 else 2, len(by_label))
    legend_rows = int(np.ceil(len(by_label) / ncol))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=ncol, frameon=False)
    fig.tight_layout(rect=(0, (0.06 + 0.05 * legend_rows) / rows, 1, 1))
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="+", default=["deepsea10", "cartpole"], choices=list(ENVS))
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--budget", choices=["smoke", "short", "long"], default="short")
    p.add_argument("--steps", type=int, default=None, help="Budget direkt in Schritten (überschreibt --budget)")
    p.add_argument("--out", type=Path, default=None, help="Standard: results/benchmark/<budget>")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--force", action="store_true", help="fertige Läufe neu rechnen")
    p.add_argument("--plot-only", action="store_true")
    skip = {"total_steps"}
    for f in fields(AgentConfig):
        if f.name not in skip:
            kind = _parse_bool if isinstance(f.default, bool) else type(f.default)  # bool("0") wäre True
            p.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=None)
    args = p.parse_args()
    out = args.out or Path("results/benchmark") / (f"steps{args.steps}" if args.steps else args.budget)
    overrides = {f.name: getattr(args, f.name) for f in fields(AgentConfig)
                 if f.name not in skip and getattr(args, f.name) is not None}

    if not args.plot_only:
        jobs = []
        for env in args.envs:
            (out / env).mkdir(parents=True, exist_ok=True)
            cfg = make_config(env, args.steps, args.budget, **overrides)
            for v in args.variants:
                for s in args.seeds:
                    path = out / env / f"{v}_seed{s}.json"
                    if path.exists() and not args.force:
                        continue
                    jobs.append((env, v, s, cfg, str(path)))
        print(f"{len(jobs)} Läufe offen -> {out}")
        start = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(_job, j) for j in jobs]
            for i, f in enumerate(as_completed(futures), 1):
                print(f"  [{i}/{len(jobs)}] {Path(f.result()).parent.name}/{Path(f.result()).stem}"
                      f"  ({time.perf_counter() - start:.0f}s)", flush=True)

    results = load(out)
    if not results:
        print("Keine Ergebnisse gefunden.")
        return
    text = summary(results)
    print("\n" + text)
    (out / "summary.txt").write_text(text)
    plot(results, out / "lernkurven.png")
    print(f"\nGespeichert: {out / 'summary.txt'}\n             {out / 'lernkurven.png'}")


if __name__ == "__main__":
    main()
