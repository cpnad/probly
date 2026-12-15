"""Ergebnisse von eval_eth.py über mehrere Läufe zusammenfassen.

Beispiel:
    python tools/eth_report.py runs/eth_sport "runs/quick_transfer/quick_*_2026*" "runs/compare/1500k_2seeds/seed*/*"

Schreibt ``<out_dir>/alle_laeufe.csv`` (eine Zeile je Lauf, Bedingung und Modus) und ``<out_dir>/tabellen.md``.
Je Lauf wird die epistemische Unsicherheit im ETH-Modell ins Verhältnis zur Unsicherheit in simglucose gesetzt
(Modus "agent", Testpatienten; aus eval_shift/summary.csv Bedingung S0, sonst aus eval/summary.csv).
"""

from __future__ import annotations

import glob
import os
import sys

import pandas as pd
import yaml

QUICK_LABELS = {
    "quick_A": "A ohne probly",
    "quick_B": "B nur Bonus",
    "quick_C": "C Stützräder",
    "quick_D": "D Fallback immer",
}
METRICS = ["tir_full_day", "time_below_70", "time_below_54", "time_above_180", "post_sport_tir", "post_sport_below_70",
           "terminated", "fallback_rate", "epistemic_mean"]


def describe_run(run_dir: str) -> dict:
    name = os.path.basename(run_dir.rstrip("/"))
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    infl = cfg["influence"]
    probly = bool(infl.get("exploration_bonus")) or bool(infl.get("safety_fallback"))
    for prefix, label in QUICK_LABELS.items():
        if name.startswith(prefix):
            return {"run": name, "gruppe": "Schnelltest 40k (SAC)", "variante": label, "seed": cfg.get("seed", 0)}
    algo = name.rsplit("_", 2)[0]  # z. B. sac_continuous
    return {
        "run": name,
        "gruppe": "1500k " + ("mit probly" if probly else "ohne probly"),
        "variante": algo,
        "seed": cfg.get("seed", 0),
    }


def simglucose_epistemic(run_dir: str) -> float:
    shift = os.path.join(run_dir, "eval_shift", "summary.csv")
    if os.path.exists(shift):
        t = pd.read_csv(shift)
        t = t[(t["shift"] == "S0_normal") & (t["mode"] == "agent")]
        if len(t):
            return float(t.epistemic_mean.mean())
    ev = os.path.join(run_dir, "eval", "summary.csv")
    if os.path.exists(ev):
        t = pd.read_csv(ev)
        return float(t[t["mode"] == "agent"].epistemic_mean.mean())
    return float("nan")


def fmt(x: float, pct: bool = True) -> str:
    if pd.isna(x):
        return "–"
    return f"{x * 100:.1f}".replace(".", ",") if pct else f"{x:.2f}".replace(".", ",")


def table(df: pd.DataFrame, value: str, mode: str, rows: str, pct: bool = True) -> str:
    sub = df[df["mode"] == mode].pivot_table(index=rows, columns="condition", values=value, aggfunc="mean")
    cols = list(sub.columns)
    lines = ["| " + rows + " | " + " | ".join(c.split("_")[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for idx, r in sub.iterrows():
        lines.append(f"| {idx} | " + " | ".join(fmt(r[c], pct) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    out_dir, patterns = sys.argv[1], sys.argv[2:]
    run_dirs = sorted({d for p in patterns for d in glob.glob(p) if os.path.exists(os.path.join(d, "eval_eth", "summary.csv"))})
    if not run_dirs:
        raise SystemExit("Keine Läufe mit eval_eth/summary.csv gefunden.")
    frames = []
    for d in run_dirs:
        t = pd.read_csv(os.path.join(d, "eval_eth", "summary.csv"))
        info = describe_run(d)
        sim_epi = simglucose_epistemic(d)
        agg = t.groupby(["condition", "mode"])[METRICS].mean().reset_index()
        for k, v in info.items():
            agg[k] = v
        agg["epistemic_vs_simglucose"] = agg["epistemic_mean"] / sim_epi
        agg["n_tage"] = t.groupby(["condition", "mode"]).size().values
        frames.append(agg)
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "alle_laeufe.csv"), index=False)

    df["zeile"] = df["gruppe"] + " · " + df["variante"]
    bb = df[df["mode"] == "bb"].groupby("condition")[["tir_full_day", "time_below_70", "post_sport_below_70"]].mean()
    parts = [f"Läufe: {len(run_dirs)}. Werte in %, gemittelt über ETH-Patienten, Tage und (bei 1500k) Seeds.\n"]
    for title, value, mode, pct in [
        ("TIR ohne Fallback (Agent allein), ganzer Tag", "tir_full_day", "agent", True),
        ("TIR mit Fallback", "tir_full_day", "agent+fallback", True),
        ("Zeit unter 70 mg/dl ohne Fallback", "time_below_70", "agent", True),
        ("Zeit unter 70 mg/dl in den 6 h ab Sportbeginn, ohne Fallback", "post_sport_below_70", "agent", True),
        ("Abgebrochene Tage (BG < 40 oder > 500) ohne Fallback", "terminated", "agent", True),
        ("Fallback-Anteil im Lauf mit Fallback", "fallback_rate", "agent+fallback", True),
        ("Epistemische Unsicherheit ohne Fallback, relativ zu simglucose (1,00 = wie im Training)", "epistemic_vs_simglucose", "agent", False),
    ]:
        parts.append(f"## {title}\n\n" + table(df, value, mode, "zeile", pct) + "\n")
    bb_lines = ["| Bedingung | TIR | <70 | <70 nach Sport |", "|---|---|---|---|"]
    for cond, r in bb.iterrows():
        bb_lines.append(f"| {cond} | {fmt(r.tir_full_day)} | {fmt(r.time_below_70)} | {fmt(r.post_sport_below_70)} |")
    parts.append("## BB-Regler (Vergleich)\n\n" + "\n".join(bb_lines) + "\n")
    with open(os.path.join(out_dir, "tabellen.md"), "w") as f:
        f.write("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
