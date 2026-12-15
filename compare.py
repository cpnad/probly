r"""Vergleich kontinuierlicher vs. diskreter Insulin-Aktionen über mehrere Agenten.

Varianten (alle mit demselben probly-Dynamik-Ensemble für Fallback + Bonus):
    ppo_continuous   PPO, kontinuierlich         \ gleicher Algorithmus, nur Aktionsraum anders
    ppo_discrete     PPO, diskret (7x5 Stufen)   /
    sac_continuous   SAC, kontinuierlich         \ jeweils der typische Off-Policy-Algorithmus
    dqn_discrete     DQN, diskret (35 Aktionen)  /
    ensdqn_discrete  Ensemble-DQN nach probly-Fork (5 Q-Köpfe, LCB-Vorsicht bei der Auswertung)

Verglichen werden die Paare in PAIRS (Lernkurven je Paar + Signifikanztests).

1) Trainieren + auswerten (alle Läufe parallel, jeweils mehrere Seeds):
    python compare.py train --seeds 0 1 2 --timesteps 500000
    python compare.py train --seeds 0 1 2 --timesteps 500000 --variants sac_continuous dqn_discrete ensdqn_discrete --tag v1
   Weitere Varianten in denselben --tag zu schon vorhandenen Läufen hinzufügen geht auch.

2) Bericht erzeugen (läuft am Ende von "train" automatisch, geht aber auch einzeln):
    python compare.py report runs/compare/<tag>

Ordner:
    runs/compare/<tag>/seed0/<variante>_<datum>/   Läufe mit Seed 0
    runs/compare/<tag>/seed1/<variante>_<datum>/   Läufe mit Seed 1
    runs/compare/<tag>/logs/                       Konsolenausgabe je Lauf

Ergebnis in runs/compare/<tag>/report/:
    learning_curves.png             Lernkurven aller Varianten (Mittel ± Std über Seeds)
    learning_curves_<a>_vs_<b>.png  Lernkurven je Vergleichspaar
    eval_boxplot.png                klinische Kennzahlen auf den Testpatienten
    training_summary.csv            Lerngeschwindigkeit, End-TIR, Laufzeit pro Lauf
    eval_summary.csv                Testergebnis pro Variante und Modus (Mittel ± Std über Seeds)
    stats.csv                       Signifikanztests je Paar
    report.md                       alles zusammengefasst
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # scipy: kleine Stichproben / exakte Gleichheit
warnings.filterwarnings("ignore", category=UserWarning, module="scipy")

# Reihenfolge = Startreihenfolge (langsame Varianten zuerst)
VARIANTS = {
    "sac_continuous": "configs/sac_continuous.yaml",
    "ensdqn_discrete": "configs/ensdqn_discrete.yaml",
    "dqn_discrete": "configs/dqn_discrete.yaml",
    "ppo_continuous": "configs/ppo_continuous.yaml",
    "ppo_discrete": "configs/ppo_discrete.yaml",
}
LABELS = {"ppo_continuous": "PPO kont.", "ppo_discrete": "PPO diskr.", "sac_continuous": "SAC kont.",
          "dqn_discrete": "DQN diskr.", "ensdqn_discrete": "Ens-DQN diskr."}
COLORS = {"ppo_continuous": "#2a6fdb", "ppo_discrete": "#e07a1f", "sac_continuous": "#2ca02c",
          "dqn_discrete": "#d62728", "ensdqn_discrete": "#9467bd"}
# (a, b): Unterschied wird als b - a angegeben
PAIRS = [
    ("ppo_continuous", "ppo_discrete"),
    ("sac_continuous", "dqn_discrete"),
    ("sac_continuous", "ensdqn_discrete"),
    ("dqn_discrete", "ensdqn_discrete"),
]
EVAL_METRICS = ["tir_full_day", "tir_70_180", "time_below_70", "time_below_54", "time_above_180", "time_above_250", "mean_bg", "steps"]
FULL_EPISODE = 480  # 24 h à 3 min


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], log_path: str) -> int:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    with open(log_path, "a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        return subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def _train_and_eval(variant: str, seed: int, args, group: str) -> str | None:
    name = f"{variant}_s{seed}"
    log_path = os.path.join(group, "logs", f"{name}.log")
    seed_dir = os.path.join(group, f"seed{seed}")  # Läufe nach Seed sortiert: <tag>/seed0/..., <tag>/seed1/...
    run_name = os.path.relpath(os.path.join(seed_dir, variant), "runs")
    t0 = time.time()
    overrides = [f"run_name={run_name}", f"seed={seed}", f"device={args.device}", *args.set]
    code = _run([sys.executable, "train.py", "--config", VARIANTS[variant], "--timesteps", str(args.timesteps), "--set", *overrides], log_path)
    runs = sorted(glob.glob(os.path.join(seed_dir, f"{variant}_*")))
    if code != 0 or not runs:
        print(f"  FEHLER beim Training {name} (siehe {log_path})")
        return None
    run_dir = runs[-1]
    print(f"  {name}: Training fertig nach {(time.time() - t0) / 60:.1f} min -> Auswertung")
    code = _run([sys.executable, "evaluate.py", run_dir, "--episodes", str(args.eval_episodes)], log_path)
    if code != 0:
        print(f"  FEHLER bei der Auswertung {name} (siehe {log_path})")
    else:
        print(f"  {name}: fertig nach {(time.time() - t0) / 60:.1f} min")
    return run_dir


def cmd_train(args) -> None:
    tag = args.tag or f"{datetime.now():%Y%m%d_%H%M%S}"
    group = os.path.join("runs", "compare", tag)
    os.makedirs(os.path.join(group, "logs"), exist_ok=True)
    jobs = [(v, s) for v in args.variants for s in args.seeds]
    parallel = args.parallel or min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    print(f"{len(jobs)} Läufe ({', '.join(args.variants)} × Seeds {args.seeds}), {args.timesteps} Schritte, {parallel} parallel -> {group}")
    print(f"Fortschritt: tail -f {group}/logs/*.log   |   TensorBoard: tensorboard --logdir {group}")
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(lambda job: _train_and_eval(*job, args, group), jobs))
    make_report(group)


# --------------------------------------------------------------------------- #
# Auswertung
# --------------------------------------------------------------------------- #
def find_runs(group: str) -> pd.DataFrame:
    rows = []
    for cfg_path in sorted(glob.glob(os.path.join(group, "**", "config.yaml"), recursive=True)):
        run_dir = os.path.dirname(cfg_path)
        if not os.path.exists(os.path.join(run_dir, "agent.zip")):
            print(f"  übersprungen (Training nicht fertig): {run_dir}")
            continue
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        variant = f"{cfg['agent']['algo'].lower()}_{cfg['env'].get('action_type', 'continuous')}"
        rows.append({"run_dir": run_dir, "variant": variant, "seed": cfg["seed"]})
    if not rows:
        raise SystemExit(f"Keine Läufe in {group} gefunden.")
    return pd.DataFrame(rows)


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(y) < k:
        return y
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def load_curves(runs: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """Pro Lauf: timesteps, TIR, Hypo, Episodenlänge, Reward (aus uncertainty_log.csv + progress.csv)."""
    curves: dict[str, list[pd.DataFrame]] = {}
    for r in runs.itertuples():
        unc_path = os.path.join(r.run_dir, "uncertainty_log.csv")
        prog_path = os.path.join(r.run_dir, "progress.csv")
        if not (os.path.exists(unc_path) and os.path.exists(prog_path)):
            continue
        try:
            unc = pd.read_csv(unc_path)
            prog = pd.read_csv(prog_path)
        except pd.errors.EmptyDataError:
            continue
        if unc.empty or "rollout/ep_len_mean" not in prog:
            continue
        prog = prog.dropna(subset=["rollout/ep_len_mean"])[["time/total_timesteps", "rollout/ep_len_mean", "rollout/ep_rew_mean", "time/time_elapsed"]]
        prog.columns = ["timesteps", "ep_len", "ep_rew", "time_elapsed"]
        df = pd.merge_asof(unc.sort_values("timesteps"), prog.sort_values("timesteps"), on="timesteps", direction="backward")
        df["seed"] = r.seed
        df["run_dir"] = r.run_dir
        curves.setdefault(r.variant, []).append(df)
    return {v: curves[v] for v in sorted(curves, key=_order)}


def _order(variant: str) -> int:
    order = list(LABELS)
    return order.index(variant) if variant in order else len(order)


def _label(variant: str) -> str:
    return LABELS.get(variant, variant)


def training_summary(curves: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for variant, dfs in curves.items():
        for df in dfs:
            t = df.timesteps.to_numpy()
            tir_col = "ep_tir_full_day" if "ep_tir_full_day" in df and df.ep_tir_full_day.notna().any() else "ep_tir_70_180"
            tir = df[tir_col].to_numpy(dtype=float)
            ep_len = _smooth(df.ep_len.to_numpy(dtype=float), 5)
            tail = df[df.timesteps >= 0.9 * t.max()]
            full = t[ep_len >= 0.95 * FULL_EPISODE]
            valid = np.isfinite(tir)
            rows.append(
                {
                    "variant": variant,
                    "seed": int(df.seed.iloc[0]),
                    "timesteps": int(t.max()),
                    # Durchschnitt über das ganze Training = Fläche unter der Lernkurve (Lerngeschwindigkeit)
                    "tir_auc": float(np.trapezoid(tir[valid], t[valid]) / (t[valid].max() - t[valid].min())) if valid.sum() > 1 else np.nan,
                    "final_tir": float(tail[tir_col].mean()),
                    "final_tir_survived": float(tail.ep_tir_70_180.mean()),
                    "final_below_70": float(tail.ep_time_below_70.mean()),
                    "final_ep_len": float(tail.ep_len.mean()),
                    "final_ep_rew": float(tail.ep_rew.mean()),
                    # erster Zeitpunkt, ab dem Episoden (geglättet) fast immer den ganzen Tag ohne Abbruch laufen
                    "steps_to_full_episode": int(full[0]) if len(full) else np.nan,
                    "train_minutes": float(df.time_elapsed.max() / 60) if df.time_elapsed.notna().any() else np.nan,
                    "fallback_rate": float(df.fallback_mean.mean()) if "fallback_mean" in df else np.nan,
                }
            )
    return pd.DataFrame(rows)


def load_eval(runs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for r in runs.itertuples():
        path = os.path.join(r.run_dir, "eval", "summary.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["variant"] = r.variant
            df["seed"] = r.seed
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _tests(a: pd.Series, b: pd.Series, paired: bool) -> dict:
    out = {"mean_a": a.mean(), "mean_b": b.mean(), "diff_b_minus_a": b.mean() - a.mean()}
    if paired and len(a) >= 2:
        diff = b.to_numpy() - a.to_numpy()
        out["p_wilcoxon_paired"] = float(stats.wilcoxon(b, a).pvalue) if np.any(diff != 0) else 1.0
    elif not paired and len(a) >= 2 and len(b) >= 2:
        out["p_welch_seeds"] = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
    return out


def significance(ev: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Tests für jedes Paar in PAIRS (Unterschied = b - a).

    - Wilcoxon (gepaart): pro Testpatient und Episode über Seeds gemittelt; alle Varianten sehen
      exakt dieselben Patienten und Mahlzeit-Szenarien -> gepaarter Vergleich.
    - Welch-t (Seeds): Mittelwert pro Seed als unabhängige Stichprobe (konservativ, wenige Seeds).
    Zusätzlich beim Ensemble-DQN: Auswertung mit LCB-Vorsicht ("agent") vs. ohne ("agent_mean").
    """
    rows = []
    present = set(train.variant) | (set(ev.variant) if not ev.empty else set())
    for a, b in PAIRS:
        if not {a, b} <= present:
            continue
        pair = f"{a} vs {b}"
        for mode in ("agent", "agent+fallback"):
            sub = ev[ev["mode"] == mode] if not ev.empty else ev
            if sub.empty:
                continue
            for m in [m for m in EVAL_METRICS if m in sub]:
                piv = sub.pivot_table(index=["patient", "episode"], columns="variant", values=m, aggfunc="mean")
                if not {a, b} <= set(piv.columns):
                    continue
                piv = piv[[a, b]].dropna()
                row = {"pair": pair, "mode": mode, "metric": m, **_tests(piv[a], piv[b], paired=True)}
                seed_means = sub.groupby(["variant", "seed"])[m].mean()
                row["p_welch_seeds"] = _tests(seed_means[a], seed_means[b], paired=False).get("p_welch_seeds", np.nan)
                rows.append(row)
        for m in ("tir_auc", "final_tir", "final_tir_survived", "final_below_70", "final_ep_len", "steps_to_full_episode"):
            va = train.loc[train.variant == a, m].dropna()
            vb = train.loc[train.variant == b, m].dropna()
            rows.append({"pair": pair, "mode": "training", "metric": m, **_tests(va, vb, paired=False)})
    if not ev.empty and "agent_mean" in set(ev["mode"]):
        for variant in sorted(set(ev.loc[ev["mode"] == "agent_mean", "variant"])):
            sub = ev[ev.variant == variant]
            for m in [m for m in EVAL_METRICS if m in sub]:
                piv = sub.pivot_table(index=["patient", "episode"], columns="mode", values=m, aggfunc="mean")[["agent_mean", "agent"]].dropna()
                rows.append({"pair": f"{variant}: ohne LCB vs mit LCB", "mode": "agent", "metric": m,
                             **_tests(piv["agent_mean"], piv["agent"], paired=True)})
    return pd.DataFrame(rows)


def plot_curves(curves: dict[str, list[pd.DataFrame]], path: str, variants: list[str] | None = None, title: str = "") -> None:
    panels = [
        ("ep_tir_full_day", "TIR über den ganzen Tag (Abbruch = außerhalb)", 100),
        ("ep_len", "Episodenlänge (480 = ganzer Tag)", 1),
        ("env_reward_mean", "Reward pro Schritt (ohne Bonus)", 1),
        ("ep_tir_70_180", "TIR der überlebten Zeit", 100),
        ("ep_time_below_70", "Zeit unter 70 (Hypo) der überlebten Zeit", 100),
        ("fallback_mean", "Fallback-Anteil (BBController übernimmt)", 100),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), sharex=True)
    for ax, (col, panel_title, scale) in zip(axes.flat, panels):
        for variant, dfs in curves.items():
            if variants is not None and variant not in variants:
                continue
            dfs = [d for d in dfs if col in d and d[col].notna().any()]
            if not dfs:
                continue
            grid = np.linspace(0, min(d.timesteps.max() for d in dfs), 200)
            ys = np.array([np.interp(grid, d.timesteps, _smooth(d[col].ffill().bfill().to_numpy(dtype=float), 10)) for d in dfs]) * scale
            mean, std = ys.mean(0), ys.std(0)
            color = COLORS.get(variant, "#444444")
            style = "--" if variant.endswith("discrete") else "-"
            ax.plot(grid, mean, color=color, linestyle=style, label=f"{_label(variant)} (n={len(dfs)})")
            ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.15)
        ax.set_title(panel_title + (" [%]" if scale == 100 else ""))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Trainingsschritte")
    axes[0, 0].legend()
    fig.suptitle((title or "Kontinuierliche (—) vs. diskrete (- -) Insulin-Aktionen") + " - Mittel ± Std über Seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_eval(ev: pd.DataFrame, path: str) -> None:
    metrics = [m for m in ("tir_full_day", "steps", "time_below_70", "time_above_180") if m in ev]
    variants = sorted(set(ev.variant), key=_order)
    fig, axes = plt.subplots(2, 2, figsize=(max(12, 1.3 * (2 * len(variants) + 1)), 9))
    for ax, m in zip(axes.flat, metrics):
        data, labels, colors, hatches = [], [], [], []
        scale = 1 if m in ("mean_bg", "steps") else 100
        for variant in variants:
            for mode, short in (("agent", ""), ("agent+fallback", "\n+Fallback")):
                vals = ev[(ev["mode"] == mode) & (ev.variant == variant)][m].dropna()
                if not vals.empty:
                    data.append(vals * scale)
                    labels.append(_label(variant).replace(" ", "\n", 1) + short)
                    colors.append(COLORS.get(variant, "#444444"))
                    hatches.append("//" if mode == "agent+fallback" else "")
        bb = ev[ev["mode"] == "bb"].drop_duplicates(["patient", "episode"])[m].dropna()  # BB ist für alle gleich
        if not bb.empty:
            data.append(bb * scale)
            labels.append("BB-\nRegler")
            colors.append("#888888")
            hatches.append("")
        box = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, c, h in zip(box["boxes"], colors, hatches):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
            patch.set_hatch(h)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
        ax.set_title({"tir_full_day": "TIR über den ganzen Tag [%]", "steps": "überlebte Schritte (480 = ganzer Tag)",
                      "time_below_70": "Zeit unter 70 der überlebten Zeit [%]",
                      "time_above_180": "Zeit über 180 der überlebten Zeit [%]"}.get(m, m))
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Testpatienten: Agent allein (voll) und mit Fallback (schraffiert), BBController grau")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fmt(mean: float, std: float, pct: bool) -> str:
    return f"{100 * mean:.1f} ± {100 * std:.1f}" if pct else f"{mean:.1f} ± {std:.1f}"


def make_report(group: str) -> None:
    runs = find_runs(group)
    out = os.path.join(group, "report")
    os.makedirs(out, exist_ok=True)

    curves = load_curves(runs)
    train = training_summary(curves)
    train.to_csv(os.path.join(out, "training_summary.csv"), index=False)
    plot_curves(curves, os.path.join(out, "learning_curves.png"))
    pair_plots = []
    for a, b in PAIRS:
        if a in curves and b in curves:
            name = f"learning_curves_{a}_vs_{b}.png"
            plot_curves(curves, os.path.join(out, name), [a, b], f"{_label(a)} vs. {_label(b)}")
            pair_plots.append((f"{_label(a)} vs. {_label(b)}", name))

    ev = load_eval(runs)
    lines = [f"# Vergleich kontinuierlich vs. diskret ({group})", ""]
    lines += ["Läufe: " + ", ".join(f"{_label(v)}: {len(d)} Seeds" for v, d in curves.items()), ""]
    lines += ["## Training (Mittel ± Std über Seeds)", ""]
    if train.empty:
        train = pd.DataFrame(columns=["variant", "seed"])
    agg = train.groupby("variant").agg(["mean", "std"])
    agg = agg.loc[sorted(agg.index, key=_order)]
    tcols = {"tir_auc": ("TIR ganzer Tag, Ø über Training (Lerngeschw.) [%]", True), "final_tir": ("TIR ganzer Tag, letzte 10 % [%]", True),
             "final_tir_survived": ("TIR überlebte Zeit, letzte 10 % [%]", True),
             "final_below_70": ("Zeit <70 letzte 10 % [%]", True), "final_ep_len": ("Episodenlänge letzte 10 %", False),
             "steps_to_full_episode": ("Schritte bis volle Tage", False), "train_minutes": ("Trainingszeit [min]", False)}
    lines += ["| Kennzahl | " + " | ".join(_label(v) for v in agg.index) + " |", "|---|" + "---|" * len(agg.index)]
    for col, (label, pct) in tcols.items():
        lines.append(f"| {label} | " + " | ".join(_fmt(agg.loc[v, (col, 'mean')], agg.loc[v, (col, 'std')], pct) for v in agg.index) + " |")
    lines.append("")

    if not ev.empty:
        cols_present = [c for c in EVAL_METRICS + ["fallback_rate", "q_std_mean"] if c in ev]
        per_seed = ev.groupby(["variant", "mode", "seed"])[cols_present].mean()
        table = per_seed.groupby(["variant", "mode"]).agg(["mean", "std"])
        modes_order = {"agent": 0, "agent+fallback": 1, "agent_mean": 2, "bb": 3}
        table = table.loc[sorted(table.index, key=lambda i: (_order(i[0]), modes_order.get(i[1], 9)))]
        table.to_csv(os.path.join(out, "eval_summary.csv"))
        plot_eval(ev, os.path.join(out, "eval_boxplot.png"))
        lines += ["## Testpatienten (Mittel ± Std über Seeds)", "",
                  "Modi: agent = Agent allein, agent+fallback = mit Dynamik-Ensemble-Fallback, "
                  "agent_mean = Ensemble-DQN ohne LCB-Vorsicht (beta=0). "
                  "tir_full_day = Zeit im Zielbereich bezogen auf den ganzen Tag (Hauptkennzahl). "
                  "steps = überlebte Schritte (480 = ganzer Tag); die übrigen Prozentwerte gelten nur für die überlebte Zeit.", ""]
        cols = [c for c in ["tir_full_day", "steps", "tir_70_180", "time_below_70", "time_below_54", "time_above_180", "mean_bg", "fallback_rate"] if c in ev]
        lines += ["| Variante | Modus | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        bb_done = False
        for (variant, mode), row in table.iterrows():
            if mode == "bb":
                if bb_done:
                    continue  # BBController ist für alle Varianten identisch
                bb_done = True
            name = "BBController" if mode == "bb" else _label(variant)
            lines.append(f"| {name} | {mode} | " + " | ".join(_fmt(row[(c, 'mean')], row[(c, 'std')], c not in ("mean_bg", "steps")) for c in cols) + " |")
        lines.append("")

    sig = significance(ev, train) if not ev.empty else significance(pd.DataFrame(columns=["mode"]), train)
    sig.to_csv(os.path.join(out, "stats.csv"), index=False)
    lines += ["## Signifikanz je Paar (Unterschied = b − a)", "",
              "p_wilcoxon_paired: gepaart über Testpatient × Episode; p_welch_seeds: Seeds als Stichprobe. p < 0.05 = Unterschied wahrscheinlich kein Zufall.", "",
              sig.round(4).to_markdown(index=False) if hasattr(sig, "to_markdown") and _has_tabulate() else sig.round(4).to_string(index=False), ""]
    lines += ["![Lernkurven](learning_curves.png)", ""]
    for title, name in pair_plots:
        lines += [f"### {title}", "", f"![{title}]({name})", ""]
    lines += ["![Testpatienten](eval_boxplot.png)", ""]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n".join(lines[: lines.index("## Signifikanz je Paar (Unterschied = b − a)")]))
    print(sig.round(4).to_string(index=False))
    print(f"\nBericht: {out}/report.md")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="Varianten trainieren, auswerten und Bericht erzeugen")
    t.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--timesteps", type=int, default=500_000)
    t.add_argument("--tag", default=None, help="Name des Vergleichsordners (Standard: Datum_Uhrzeit)")
    t.add_argument("--parallel", type=int, default=None, help="gleichzeitige Läufe (Standard: CPU-Kerne - 1)")
    t.add_argument("--eval-episodes", type=int, default=5, help="Testtage pro Testpatient (gleich für alle Varianten)")
    t.add_argument("--device", default="cpu", help="cpu ist für kleine Netze und viele parallele Läufe meist am schnellsten")
    t.add_argument("--set", nargs="*", default=[], help="weitere Overrides für ALLE Varianten, z.B. influence.bonus_beta=0.1")
    r = sub.add_parser("report", help="Bericht für einen vorhandenen Vergleichsordner erzeugen")
    r.add_argument("group", help="z.B. runs/compare/20261204_120000")
    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    else:
        make_report(args.group)


if __name__ == "__main__":
    main()
