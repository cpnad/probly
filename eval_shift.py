"""Trainierte Agenten unter neuen Bedingungen testen (Schritt 2 in docs/PLAN_probly_transfer.md).

Je Bedingung aus ``glucose_rl.shift.SHIFTS`` und Testpatient laufen drei Modi wie in evaluate.py:
    agent+fallback, agent (Fallback aus), bb (nur BB-Regler).

Beispiel:
    python eval_shift.py runs/quick_transfer/quick_C_stuetzraeder_20261214_103223 --episodes 2
"""

from __future__ import annotations

import argparse
import functools
import os

import pandas as pd

import evaluate
from glucose_rl.env import GlucoseEnv, episode_metrics, expand_patients
from glucose_rl.factory import build_estimator, get_algo, load_config, resolve_device
from glucose_rl.shift import SHIFTS, ShiftedGlucoseEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--shifts", nargs="*", default=list(SHIFTS))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    patients = expand_patients(cfg["eval_patients"])
    estimator = build_estimator(cfg, GlucoseEnv(**cfg["env"]).observation_space.shape[0])
    estimator.load(os.path.join(args.run_dir, "uncertainty_model.pt"))
    model = get_algo(cfg).load(os.path.join(args.run_dir, "agent"), device=resolve_device(cfg.get("device", "auto")))
    full_len = int(cfg["env"]["episode_hours"] * 60 / 3)

    rows = []
    for shift in args.shifts:
        evaluate.GlucoseEnv = functools.partial(ShiftedGlucoseEnv, **SHIFTS[shift])  # run_episode baut die Umgebung damit
        for patient in patients:
            for ep in range(args.episodes):
                for mode in ("agent+fallback", "agent", "bb"):
                    df = evaluate.run_episode(cfg, model, estimator, patient, args.seed + ep, mode)
                    rows.append(
                        {
                            "shift": shift,
                            "patient": patient,
                            "episode": ep,
                            "mode": mode,
                            **episode_metrics(df.bg.tolist(), full_len),
                            "steps": len(df),
                            "fallback_rate": float(df.fallback.mean()),
                            "epistemic_mean": float(df.unc_epistemic.mean()),
                        }
                    )
        print(f"fertig: {shift}", flush=True)

    out = os.path.join(args.run_dir, "eval_shift")
    os.makedirs(out, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(table.pivot_table(index="shift", columns="mode", values="tir_full_day").round(3))


if __name__ == "__main__":
    main()
