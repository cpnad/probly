"""In simglucose trainierte Agenten ohne neues Training im ETH T1D Exercise Model testen, mit Sport.

Je Lauf, Bedingung aus ``glucose_rl.eth.SPORT_CONDITIONS``, ETH-Patient und Tag laufen drei Modi wie in evaluate.py:
    agent+fallback, agent (Fallback aus), bb (nur BB-Regler).
Ergebnis je Lauf: ``<run_dir>/eval_eth/summary.csv``. Zusammenfassen über mehrere Läufe: tools/eth_report.py

Beispiel:
    python eval_eth.py runs/quick_transfer/quick_C_stuetzraeder_20261214_103223 --episodes 2
    python eval_eth.py runs/... --conditions E0_ohne_sport E2_sport_60pct_60min --patients eth_children
"""

from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import pandas as pd

import evaluate
from glucose_rl.env import episode_metrics
from glucose_rl.eth import SPORT_CONDITIONS, ETHGlucoseEnv, expand_eth_patients
from glucose_rl.factory import build_estimator, get_algo, load_config

AFTER_SPORT_MIN = 6 * 60  # Fenster nach Sportbeginn für die Kennzahlen "nach Sport"


def window_metrics(bg: np.ndarray, start_step: int | None, n_steps: int, full_len: int) -> dict[str, float]:
    """Kennzahlen im Fenster ab Sportbeginn.

    post_sport_tir: Anteil im Zielbereich; Schritte nach einem Abbruch zählen als außerhalb (wie tir_full_day).
    post_sport_below_70: Anteil unter 70 mg/dl über die gelaufene Zeit im Fenster.
    """
    if start_step is None:
        return {"post_sport_tir": np.nan, "post_sport_below_70": np.nan}
    expected = min(n_steps, full_len - start_step)
    window = bg[start_step : start_step + expected]
    return {
        "post_sport_tir": float(((window >= 70) & (window <= 180)).sum() / expected),
        "post_sport_below_70": float(np.mean(window < 70)) if len(window) else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--conditions", nargs="*", default=list(SPORT_CONDITIONS))
    parser.add_argument("--patients", nargs="*", default=["eth_all"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cpu", help="cpu ist für die kleinen Netze am schnellsten")
    args = parser.parse_args()

    base = load_config(os.path.join(args.run_dir, "config.yaml"))
    base["device"] = args.device
    patients = expand_eth_patients(args.patients)
    probe = ETHGlucoseEnv(**{k: v for k, v in base["env"].items() if k != "patients"}, patients=patients)
    estimator = build_estimator(base, probe.observation_space.shape[0])
    estimator.load(os.path.join(args.run_dir, "uncertainty_model.pt"))
    model = get_algo(base).load(os.path.join(args.run_dir, "agent"), device=args.device)
    sample_time = 3
    full_len = int(base["env"]["episode_hours"] * 60 / sample_time)

    rows = []
    for cond in args.conditions:
        cfg = copy.deepcopy(base)
        cfg["simulator"] = "eth"
        cfg["eth"] = dict(SPORT_CONDITIONS[cond])
        for patient in patients:
            for ep in range(args.episodes):
                seed = args.seed + ep
                # Sportbeginn für die Kennzahlen nach Sport (gleicher Seed -> gleicher Tagesablauf)
                env_cfg = {k: v for k, v in cfg["env"].items() if k != "patients"}
                probe = ETHGlucoseEnv(**env_cfg, **cfg["eth"], patients=[patient], seed=seed)
                probe.reset(seed=seed)
                start = probe.sport_start_min
                start_step = None if start is None else start // sample_time
                for mode in ("agent+fallback", "agent", "bb"):
                    df = evaluate.run_episode(cfg, model, estimator, patient, seed, mode)
                    rows.append(
                        {
                            "condition": cond,
                            "patient": patient,
                            "episode": ep,
                            "mode": mode,
                            **episode_metrics(df.bg.tolist(), full_len),
                            **window_metrics(df.bg.to_numpy(), start_step, AFTER_SPORT_MIN // sample_time, full_len),
                            "steps": len(df),
                            "terminated": len(df) < full_len,
                            "fallback_rate": float(df.fallback.mean()),
                            "epistemic_mean": float(df.unc_epistemic.mean()),
                            "sport_start_min": start,
                        }
                    )
        print(f"fertig: {cond}", flush=True)

    out = os.path.join(args.run_dir, "eval_eth")
    os.makedirs(out, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table.pivot_table(index="condition", columns="mode", values="tir_full_day").round(3))
    print(f"\nDetails in {out}/summary.csv")


if __name__ == "__main__":
    main()
