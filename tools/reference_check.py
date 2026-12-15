"""Referenzlauf: prüfen, dass Änderungen am Code die bisherigen Ergebnisse nicht verändern.

Läuft für einige trainierte Agenten je eine Episode in evaluate.run_episode (alle Modi) und eine Episode unter
einer Bedingung aus eval_shift, und speichert die kompletten Verläufe. Mit ``compare`` wird ein zweiter Lauf
Wert für Wert mit dem ersten verglichen; jede Abweichung wird gemeldet.

Beispiel:
    python tools/reference_check.py record runs/reference/vorher
    python tools/reference_check.py record runs/reference/nachher
    python tools/reference_check.py compare runs/reference/vorher runs/reference/nachher

Gerechnet wird immer auf der CPU, damit die Zahlen exakt wiederholbar sind.
"""

from __future__ import annotations

import argparse
import functools
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluate  # noqa: E402
from glucose_rl.ensemble_dqn import EnsembleDQN  # noqa: E402
from glucose_rl.env import GlucoseEnv  # noqa: E402
from glucose_rl.factory import build_estimator, get_algo, load_config  # noqa: E402
from glucose_rl.shift import SHIFTS, ShiftedGlucoseEnv  # noqa: E402

RUNS = [
    "runs/quick_transfer/quick_A_ohne_probly_*",
    "runs/quick_transfer/quick_D_wie_bisher_*",
    "runs/compare/1500k_2seeds/seed0/ensdqn_discrete_*",
    "runs/compare/1500k_2seeds/seed0/ppo_discrete_*",
]
PATIENTS = ["child#002", "adult#005"]
SHIFT = "S4a_sensitiv_x1.3"
SEED = 1000


def load_run(run_dir: str):
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    cfg["device"] = "cpu"
    estimator = build_estimator(cfg, GlucoseEnv(**cfg["env"]).observation_space.shape[0])
    estimator.load(os.path.join(run_dir, "uncertainty_model.pt"))
    model = get_algo(cfg).load(os.path.join(run_dir, "agent"), device="cpu")
    return cfg, model, estimator


def record(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    original_env = evaluate.GlucoseEnv
    for pattern in RUNS:
        matches = sorted(glob.glob(pattern))
        if not matches:
            print(f"übersprungen (nicht gefunden): {pattern}")
            continue
        run_dir = matches[0]
        name = os.path.basename(run_dir)
        cfg, model, estimator = load_run(run_dir)
        modes = ["agent+fallback", "agent", "bb"] + (["agent_mean"] if isinstance(model, EnsembleDQN) else [])
        for cond in ("normal", SHIFT):
            evaluate.GlucoseEnv = original_env if cond == "normal" else functools.partial(ShiftedGlucoseEnv, **SHIFTS[cond])
            for patient in PATIENTS:
                for mode in modes:
                    df = evaluate.run_episode(cfg, model, estimator, patient, SEED, mode)
                    df.to_csv(os.path.join(out_dir, f"{name}__{cond}__{patient.replace('#', '')}__{mode}.csv"), index=False)
        evaluate.GlucoseEnv = original_env
        print(f"fertig: {name}", flush=True)


def compare(a_dir: str, b_dir: str) -> int:
    a_files = {os.path.basename(p) for p in glob.glob(os.path.join(a_dir, "*.csv"))}
    b_files = {os.path.basename(p) for p in glob.glob(os.path.join(b_dir, "*.csv"))}
    problems = [f"fehlt in {b_dir}: {f}" for f in sorted(a_files - b_files)]
    problems += [f"neu in {b_dir}: {f}" for f in sorted(b_files - a_files)]
    for f in sorted(a_files & b_files):
        a = pd.read_csv(os.path.join(a_dir, f))
        b = pd.read_csv(os.path.join(b_dir, f))
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            problems.append(f"{f}: Form {a.shape} vs {b.shape}")
            continue
        for col in a.columns:
            x, y = a[col], b[col]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                same = np.array_equal(x.to_numpy(float), y.to_numpy(float), equal_nan=True)
            else:
                same = x.astype(str).equals(y.astype(str))
            if not same:
                problems.append(f"{f}: Spalte {col} weicht ab")
    print(f"{len(a_files & b_files)} Verläufe verglichen")
    if problems:
        print("ABWEICHUNGEN:")
        print("\n".join(problems))
        return 1
    print("Alle Verläufe sind exakt gleich.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record").add_argument("out_dir")
    p = sub.add_parser("compare")
    p.add_argument("a_dir")
    p.add_argument("b_dir")
    args = parser.parse_args()
    if args.cmd == "record":
        record(args.out_dir)
    else:
        sys.exit(compare(args.a_dir, args.b_dir))


if __name__ == "__main__":
    main()
