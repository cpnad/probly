r"""Gesamtübersicht: Welcher Agent nutzt was, wie oft greift der Fallback, und hilft probly?

Vergleicht zwei Gruppen mit gleichen Agenten, Seeds, Schritten und Testtagen:
    mit probly   runs/compare/1500k_2seeds              Dynamik-Ensemble: Neugier-Bonus + Fallback im Training
    ohne probly  runs/compare/1500k_2seeds_ohne_probly  Bonus und Fallback im Training aus
Optional dazu der SAC-Schnelltest (runs/quick_transfer, Varianten A-D, auch unter neuen Bedingungen).

Aufruf:
    python overview.py
    python overview.py --mit runs/compare/1500k_2seeds --ohne runs/compare/1500k_2seeds_ohne_probly --out runs/overview

Ergebnis in runs/overview/:
    uebersicht.md            alles zusammengefasst (Tabellen + Lesehilfe)
    tir_uebersicht.png       TIR im Test je Agent: ohne probly / mit probly / mit probly + Fallback, BB-Regler als Linie
    lernkurven.png           TIR im Training je Agent, mit probly (—) und ohne probly (- -)
    fallback.png             Fallback-Anteil im Training (Verlauf) und im Test (Balken)
    schnelltest_sac.png      nur wenn runs/quick_transfer vorhanden: SAC A-D unter normalen und neuen Bedingungen
    tabelle_*.csv            Rohzahlen
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from compare import COLORS, LABELS, _order, _smooth, find_runs, load_curves, load_eval, training_summary  # noqa: E402

GROUPS = {"mit": "mit probly", "ohne": "ohne probly"}


# --------------------------------------------------------------------------- #
# Daten
# --------------------------------------------------------------------------- #
def run_info(run_dir: str) -> dict:
    """Was der Lauf tatsächlich verwendet hat, direkt aus seiner config.yaml."""
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    infl, agent, env = cfg["influence"], cfg["agent"], cfg["env"]
    return {
        "algo": agent["algo"],
        "aktionen": "stufenlos (2 Werte)" if env.get("action_type", "continuous") == "continuous"
        else f"Stufen ({env.get('basal_levels')}×{len(env.get('bolus_levels_carbs', []))})",
        "lernrate": agent.get("hyperparams", {}).get("learning_rate"),
        "netz": "×".join(str(x) for x in agent.get("policy_kwargs", {}).get("net_arch", [])),
        "bonus_training": bool(infl.get("exploration_bonus")),
        "fallback_training": bool(infl.get("safety_fallback")),
        "fallback_bis": infl.get("fallback_until_step"),
        "q_ensemble": agent["algo"].upper() == "ENSDQN",
        "lcb_beta": agent.get("eval_lcb_beta") if agent["algo"].upper() == "ENSDQN" else None,
        "schritte": cfg["total_timesteps"],
    }


def load_group(path: str, name: str):
    if not os.path.isdir(path):
        print(f"Gruppe '{name}' fehlt: {path}")
        return None, None, None, None
    try:
        runs = find_runs(path)
    except SystemExit:
        print(f"Gruppe '{name}': noch keine fertigen Läufe in {path}")
        return None, None, None, None
    curves = load_curves(runs)
    train = training_summary(curves)
    train["gruppe"] = name
    ev = load_eval(runs)
    if not ev.empty:
        ev["gruppe"] = name
    info = pd.DataFrame([{**run_info(r.run_dir), "variant": r.variant, "seed": r.seed, "gruppe": name} for r in runs.itertuples()])
    return curves, train, ev, info


def last_fraction(dfs: list[pd.DataFrame], col: str, frac: float = 0.1) -> float:
    vals = [d[d.timesteps >= (1 - frac) * d.timesteps.max()][col].mean() for d in dfs if col in d]
    return float(np.nanmean(vals)) if vals else np.nan


# --------------------------------------------------------------------------- #
# Tabellen
# --------------------------------------------------------------------------- #
def table_usage(info: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, gruppe), g in info.groupby(["variant", "gruppe"]):
        r = g.iloc[0]
        rows.append(
            {
                "Agent": LABELS.get(variant, variant),
                "Gruppe": GROUPS.get(gruppe, gruppe),
                "Algorithmus": r.algo,
                "Aktionen": r.aktionen,
                "Lernrate": f"{float(r.lernrate):.0e}" if r.lernrate is not None else "–",
                "Netz": r.netz,
                "Neugier-Bonus (Training)": "ja" if r.bonus_training else "nein",
                "Fallback (Training)": ("ja" + (f", bis {int(r.fallback_bis):,} Schritte".replace(",", ".") if r.fallback_bis else "")) if r.fallback_training else "nein",
                "Q-Ensemble + LCB (eigenes)": f"ja, β={r.lcb_beta}" if r.q_ensemble else "nein",
                "Seeds": len(g),
                "Schritte": f"{int(r.schritte):,}".replace(",", "."),
                "_o": _order(variant),
            }
        )
    return pd.DataFrame(rows).sort_values(["_o", "Gruppe"]).drop(columns="_o")


def table_fallback(curves_by_group: dict, ev_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gruppe, curves in curves_by_group.items():
        if curves is None:
            continue
        for variant, dfs in curves.items():
            fb = [d.fallback_mean.mean() for d in dfs if "fallback_mean" in d]
            ev = ev_all[(ev_all.gruppe == gruppe) & (ev_all.variant == variant) & (ev_all["mode"] == "agent+fallback")] if not ev_all.empty else pd.DataFrame()
            rows.append(
                {
                    "Agent": LABELS.get(variant, variant),
                    "Gruppe": GROUPS[gruppe],
                    "Fallback-Anteil Training, Ø [%]": 100 * float(np.mean(fb)) if fb else np.nan,
                    "Fallback-Anteil Training, letzte 10 % [%]": 100 * last_fraction(dfs, "fallback_mean"),
                    "Fallback-Anteil Test (Modus agent+fallback) [%]": 100 * ev.fallback_rate.mean() if not ev.empty else np.nan,
                    "Schritte mit Fallback im Test (Ø pro Tag)": ev.fallback_rate.mul(ev.steps).mean() if not ev.empty else np.nan,
                    "_o": _order(variant),
                }
            )
    return pd.DataFrame(rows).sort_values(["_o", "Gruppe"]).drop(columns="_o")


def _per_seed(ev: pd.DataFrame, gruppe: str, mode: str, variant: str) -> pd.Series:
    sel = ev[(ev.gruppe == gruppe) & (ev["mode"] == mode) & (ev.variant == variant)]
    return sel.groupby("seed").tir_full_day.mean()


def table_probly(ev: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Hilft probly? Agent allein (ohne Fallback im Test), mit probly vs. ohne probly trainiert."""
    rows = []
    for variant in sorted(set(ev.variant), key=_order):
        a = _per_seed(ev, "ohne", "agent", variant)
        b = _per_seed(ev, "mit", "agent", variant)
        c = _per_seed(ev, "mit", "agent+fallback", variant)
        key = ["seed", "patient", "episode"]
        pa = ev[(ev.gruppe == "ohne") & (ev["mode"] == "agent") & (ev.variant == variant)].set_index(key).tir_full_day
        pb = ev[(ev.gruppe == "mit") & (ev["mode"] == "agent") & (ev.variant == variant)].set_index(key).tir_full_day
        both = pd.concat([pa, pb], axis=1, keys=["ohne", "mit"]).dropna()
        p = np.nan
        if len(both) > 5 and (both.mit - both.ohne).abs().sum() > 0:
            p = float(stats.wilcoxon(both.mit, both.ohne).pvalue)
        tr = train[train.variant == variant].groupby("gruppe")
        rows.append(
            {
                "Agent": LABELS.get(variant, variant),
                "Test-TIR ohne probly [%]": 100 * a.mean() if len(a) else np.nan,
                "Test-TIR mit probly, ohne Fallback [%]": 100 * b.mean() if len(b) else np.nan,
                "Test-TIR mit probly + Fallback [%]": 100 * c.mean() if len(c) else np.nan,
                "Δ probly (ohne Fallback) [Punkte]": 100 * (b.mean() - a.mean()) if len(a) and len(b) else np.nan,
                "p (gepaart, Wilcoxon)": p,
                "Training TIR Ø ohne probly [%]": 100 * tr.tir_auc.mean().get("ohne", np.nan),
                "Training TIR Ø mit probly [%]": 100 * tr.tir_auc.mean().get("mit", np.nan),
                "Testtage je Gruppe": len(both),
            }
        )
    return pd.DataFrame(rows)


def verdict(row: pd.Series) -> str:
    d, p = row["Δ probly (ohne Fallback) [Punkte]"], row["p (gepaart, Wilcoxon)"]
    if np.isnan(d):
        return "noch keine Daten ohne probly"
    sig = not np.isnan(p) and p < 0.05
    if d > 0:
        return f"hilft (+{d:.1f} Punkte{'' if sig else ', aber nicht signifikant'})"
    return f"hilft nicht ({d:.1f} Punkte{'' if sig else ', nicht signifikant'})"


# --------------------------------------------------------------------------- #
# Diagramme
# --------------------------------------------------------------------------- #
def plot_tir(ev: pd.DataFrame, path: str) -> None:
    variants = sorted(set(ev.variant), key=_order)
    bars = [("ohne", "agent", "ohne probly", 0.35, ""), ("mit", "agent", "mit probly, ohne Fallback", 0.75, ""),
            ("mit", "agent+fallback", "mit probly + Fallback", 0.75, "//")]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w = 0.26
    for i, (gruppe, mode, label, alpha, hatch) in enumerate(bars):
        for j, v in enumerate(variants):
            s = _per_seed(ev, gruppe, mode, v) * 100
            if s.empty:
                continue
            x = j + (i - 1) * w
            ax.bar(x, s.mean(), w * 0.95, yerr=s.std(ddof=0) if len(s) > 1 else None, color=COLORS.get(v), alpha=alpha,
                   hatch=hatch, edgecolor="black", linewidth=0.5, capsize=3, label=label if j == 0 else None)
            ax.text(x, s.mean() + 1.5, f"{s.mean():.0f}", ha="center", fontsize=8)
    bb = ev[ev["mode"] == "bb"].drop_duplicates(["patient", "episode"]).tir_full_day.mean() * 100
    ax.axhline(bb, color="#555", linestyle=":", linewidth=1.5)
    ax.text(len(variants) - 0.5, bb + 1, f"BB-Regler {bb:.0f} %", ha="right", fontsize=9, color="#555")
    ax.set_xticks(range(len(variants)), [LABELS.get(v, v) for v in variants])
    ax.set_ylabel("TIR über den ganzen Tag im Test [%]")
    ax.set_ylim(0, 105)
    ax.set_title("Testpatienten: Hilft probly? (hell = ohne probly trainiert, kräftig = mit probly, schraffiert = + Fallback im Test)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _curve(dfs: list[pd.DataFrame], col: str, scale: float = 100):
    dfs = [d for d in dfs if col in d and d[col].notna().any()]
    if not dfs:
        return None
    grid = np.linspace(0, min(d.timesteps.max() for d in dfs), 200)
    ys = np.array([np.interp(grid, d.timesteps, _smooth(d[col].ffill().bfill().to_numpy(dtype=float), 10)) for d in dfs]) * scale
    return grid, ys.mean(0), ys.std(0)


def plot_learning(curves_by_group: dict, path: str) -> None:
    variants = sorted({v for c in curves_by_group.values() if c for v in c}, key=_order)
    ncols = 3
    nrows = int(np.ceil((len(variants) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.3 * nrows), sharey=True, sharex=True)
    axes = axes.flatten()
    for ax in axes[len(variants) + 1:]:
        ax.set_visible(False)
    for ax, v in zip(axes, variants):
        for gruppe, style in (("mit", "-"), ("ohne", "--")):
            c = (curves_by_group.get(gruppe) or {}).get(v)
            res = _curve(c, "ep_tir_full_day") if c else None
            if res is None:
                continue
            grid, m, s = res
            ax.plot(grid, m, style, color=COLORS.get(v), label=GROUPS[gruppe])
            ax.fill_between(grid, m - s, m + s, color=COLORS.get(v), alpha=0.12)
        ax.set_title(LABELS.get(v, v))
        ax.set_xlabel("Trainingsschritte")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    ax = axes[len(variants)]  # alle zusammen, nur mit probly
    for v in variants:
        c = (curves_by_group.get("mit") or {}).get(v)
        res = _curve(c, "ep_tir_full_day") if c else None
        if res:
            ax.plot(res[0], res[1], "--" if v.endswith("discrete") else "-", color=COLORS.get(v), label=LABELS.get(v, v))
    ax.set_title("alle, mit probly")
    ax.set_xlabel("Trainingsschritte")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    for k in range(0, len(axes), ncols):
        axes[k].set_ylabel("TIR ganzer Tag im Training [%]")
    fig.suptitle("Lernkurven: mit probly (—) und ohne probly (- -), Mittel ± Std über Seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fallback(curves_by_group: dict, ev: pd.DataFrame, path: str) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    curves = curves_by_group.get("mit") or {}
    for v, dfs in curves.items():
        res = _curve(dfs, "fallback_mean")
        if res:
            a1.plot(res[0], res[1], "--" if v.endswith("discrete") else "-", color=COLORS.get(v), label=LABELS.get(v, v))
    a1.set_title("Fallback-Anteil im Training (nur Gruppe mit probly) [%]")
    a1.set_xlabel("Trainingsschritte")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    variants = sorted(set(ev.variant), key=_order)
    w = 0.38
    for i, (gruppe, alpha) in enumerate((("mit", 0.8), ("ohne", 0.35))):
        for j, v in enumerate(variants):
            sel = ev[(ev.gruppe == gruppe) & (ev.variant == v) & (ev["mode"] == "agent+fallback")]
            if sel.empty:
                continue
            val = sel.fallback_rate.mean() * 100
            x = j + (i - 0.5) * w
            a2.bar(x, val, w * 0.95, color=COLORS.get(v), alpha=alpha, edgecolor="black", linewidth=0.5,
                   label=f"trainiert {GROUPS[gruppe]}" if j == 0 else None)
            a2.text(x, val + 0.2, f"{val:.1f}", ha="center", fontsize=8)
    a2.set_xticks(range(len(variants)), [LABELS.get(v, v).replace(" ", "\n", 1) for v in variants], fontsize=8)
    a2.set_title("Fallback-Anteil im Test (Modus agent+fallback) [%]")
    a2.grid(alpha=0.3, axis="y")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# SAC-Schnelltest (runs/quick_transfer)
# --------------------------------------------------------------------------- #
QUICK_LABELS = {"A": "A ohne probly", "B": "B nur Bonus", "C": "C Fallback nur am Anfang", "D": "D Fallback immer"}


def quick_transfer(path: str, out: str) -> pd.DataFrame | None:
    frames = []
    for d in sorted(glob.glob(os.path.join(path, "quick_*_20*"))):
        f = os.path.join(d, "eval_shift", "summary.csv")
        if os.path.exists(f):
            s = pd.read_csv(f)
            s["variante"] = os.path.basename(d).split("_")[1]
            frames.append(s)
    if not frames:
        return None
    t = pd.concat(frames)
    piv = t[t["mode"] != "bb"].pivot_table(index="shift", columns=["variante", "mode"], values="tir_full_day") * 100
    bb = t[t["mode"] == "bb"].drop_duplicates(["shift", "patient", "episode"]).groupby("shift").tir_full_day.mean() * 100
    shifts = list(piv.index)
    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.2
    colors = {"A": "#999999", "B": "#e07a1f", "C": "#2a6fdb", "D": "#2ca02c"}
    for i, v in enumerate(sorted(QUICK_LABELS)):
        if (v, "agent") not in piv:
            continue
        ax.bar(np.arange(len(shifts)) + (i - 1.5) * w, piv[(v, "agent")], w * 0.95, color=colors[v], label=QUICK_LABELS[v])
    ax.scatter(np.arange(len(shifts)), bb.reindex(shifts), marker="_", s=900, color="black", zorder=5, label="BB-Regler")
    ax.set_xticks(range(len(shifts)), [s.split("_", 1)[1].replace("_", " ") for s in shifts])
    ax.set_ylabel("TIR ganzer Tag, Agent ohne Fallback [%]")
    ax.set_title("SAC-Schnelltest (40k Schritte, 1 Seed): Agent allein unter normalen und neuen Bedingungen")
    ax.legend(fontsize=8, ncol=5, loc="lower center")
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "schnelltest_sac.png"), dpi=130)
    plt.close(fig)
    piv.columns = [f"{v} {'ohne FB' if m == 'agent' else 'mit FB'}" for v, m in piv.columns]
    piv["BB-Regler"] = bb
    return piv.round(1)


# --------------------------------------------------------------------------- #
def md(df: pd.DataFrame, floatfmt: str = ".1f") -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda x: "–" if pd.isna(x) else (f"{x:.3f}" if "p (" in c else format(x, floatfmt)))
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mit", default="runs/compare/1500k_2seeds")
    ap.add_argument("--ohne", default="runs/compare/1500k_2seeds_ohne_probly")
    ap.add_argument("--quick", default="runs/quick_transfer")
    ap.add_argument("--out", default="runs/overview")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    loaded = {g: load_group(p, g) for g, p in (("mit", args.mit), ("ohne", args.ohne))}
    curves = {g: v[0] for g, v in loaded.items()}
    train = pd.concat([v[1] for v in loaded.values() if v[1] is not None])
    ev = pd.concat([v[2] for v in loaded.values() if v[2] is not None and not v[2].empty])
    info = pd.concat([v[3] for v in loaded.values() if v[3] is not None])

    usage = table_usage(info)
    fb = table_fallback(curves, ev)
    pr = table_probly(ev, train)
    pr["Ergebnis"] = pr.apply(verdict, axis=1)
    for name, df in (("verwendung", usage), ("fallback", fb), ("probly", pr)):
        df.to_csv(os.path.join(args.out, f"tabelle_{name}.csv"), index=False)

    plot_tir(ev, os.path.join(args.out, "tir_uebersicht.png"))
    plot_learning(curves, os.path.join(args.out, "lernkurven.png"))
    plot_fallback(curves, ev, os.path.join(args.out, "fallback.png"))
    quick = quick_transfer(args.quick, args.out)

    bb = ev[ev["mode"] == "bb"].drop_duplicates(["patient", "episode"]).tir_full_day.mean() * 100
    lines = [
        "# Glukose-Agenten: Übersicht und Frage „Hilft probly?“",
        "",
        f"Erzeugt mit `python overview.py`. Gruppen: mit probly = `{args.mit}`, ohne probly = `{args.ohne}`.",
        "Beide Gruppen haben dieselben Agenten, Seeds, Trainingsschritte, Trainings- und Testpatienten und dieselben Testtage.",
        "Hauptkennzahl: **TIR über den ganzen Tag** (70–180 mg/dl). Bricht ein Tag wegen Unter- oder Überzucker ab, zählt die Restzeit als außerhalb.",
        "",
        "## 1. Wer verwendet was",
        "",
        md(usage),
        "",
        "- **probly-Dynamik-Ensemble:** 5 Netze sagen den nächsten CGM-Wert voraus; ihre Uneinigkeit ist die epistemische Unsicherheit.",
        "  Es wird in **beiden** Gruppen trainiert (damit es im Test als Fallback zuschaltbar ist), beeinflusst das Training aber nur in der Gruppe „mit probly“:",
        "  - **Neugier-Bonus:** Belohnung + β·Unsicherheit (β = 0,05), ab Schritt 5.000.",
        "  - **Fallback:** Ist die Unsicherheit über dem 95-%-Quantil der eigenen Daten, gibt der BB-Regler die Dosis.",
        "- **Q-Ensemble + LCB** gibt es nur beim Ens-DQN und gehört zu dessen Algorithmus (5 Q-Köpfe, vorsichtige Aktionswahl im Test). Es ist auch in der Gruppe „ohne probly“ an.",
        "- **Im Test** läuft jeder Agent zweimal über dieselben Tage: `agent` (Fallback aus) und `agent+fallback` (Fallback an). Dazu der BB-Regler allein.",
        "",
        "## 2. Wie oft greift der Fallback?",
        "",
        md(fb, ".2f"),
        "",
        "- Im Training greift er nur in der Gruppe „mit probly“, in der Gruppe „ohne probly“ ist er 0.",
        "- Im Test greift er nur im Modus `agent+fallback`. Weil die Schwelle relativ zu den eigenen Trainingsdaten ist, liegt der Anteil meist bei etwa 5 %.",
        "- Ein Testtag hat 480 Schritte (3 min); die letzte Spalte sagt, in wie vielen davon im Schnitt der BB-Regler übernommen hat.",
        "",
        "![Fallback](fallback.png)",
        "",
        "## 3. Hilft probly?",
        "",
        "Verglichen wird der **Agent allein (ohne Fallback im Test)**, einmal mit und einmal ohne probly trainiert. "
        "So misst man, was der Agent selbst gelernt hat. Der Fallback im Test ist ein Zusatz, den es nicht in jeder Simulation gibt.",
        "",
        md(pr),
        "",
        f"BB-Regler auf denselben Testtagen: {bb:.1f} %. p < 0,05: Unterschied wahrscheinlich kein Zufall (gepaart über Seed × Patient × Tag).",
        "",
        "![TIR](tir_uebersicht.png)",
        "",
        "## 4. Lernkurven",
        "",
        "![Lernkurven](lernkurven.png)",
        "",
    ]
    if quick is not None:
        lines += [
            "## 5. SAC-Schnelltest: Fallback nur am Anfang und neue Bedingungen",
            "",
            "Nur 40.000 Schritte und 1 Seed (`runs/quick_transfer`, Bedingungen in `glucose_rl/shift.py`); nur als erster Hinweis.",
            "A = ohne probly, B = nur Neugier-Bonus, C = Fallback nur in den ersten 15.000 Schritten, D = Fallback immer. FB = Fallback im Test. TIR ganzer Tag in %.",
            "",
            md(quick.reset_index().rename(columns={"shift": "Bedingung"})),
            "",
            "![Schnelltest](schnelltest_sac.png)",
            "",
        ]
    with open(os.path.join(args.out, "uebersicht.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"Übersicht in {args.out}/uebersicht.md")


if __name__ == "__main__":
    main()
