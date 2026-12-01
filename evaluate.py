"""Trainierten Agenten auswerten und mit dem BBController vergleichen.

Beispiel:
    python evaluate.py runs/sac_ensemble_20261125_120000
    python evaluate.py runs/... --split train            # Trainingspatienten statt Testpatienten
    python evaluate.py runs/... --patients adult child#003 --episodes 3

Verglichen werden:
    agent+fallback  : Agent, probly-Fallback aktiv
    agent           : Agent allein (Fallback aus)
    bb              : reiner Basal-Bolus-Regler (Baseline)
"""

from __future__ import annotations

import argparse
import copy
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glucose_rl.env import GlucoseEnv, episode_metrics, expand_patients  # noqa: E402
from glucose_rl.factory import ALGOS, build_estimator, load_config, resolve_device  # noqa: E402
from glucose_rl.wrappers import InfluenceConfig, UncertaintyWrapper  # noqa: E402


def run_episode(cfg, model, estimator, patient: str, seed: int, mode: str) -> pd.DataFrame:
    env_cfg = copy.deepcopy(cfg["env"])
    env_cfg["patients"] = [patient]
    infl = InfluenceConfig(**cfg["influence"])
    infl.safety_fallback = mode == "agent+fallback"
    env = UncertaintyWrapper(GlucoseEnv(**env_cfg, seed=seed), estimator, infl, train_mode=False)

    obs, info = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        if mode == "bb":
            # BB-Aktion direkt ausführen; Unsicherheit trotzdem zum Vergleich berechnen
            genv = env.glucose_env
            rate = genv.bb_rate()
            unc = estimator.quantify_single(obs, np.array([genv.insulin_feature(rate)], dtype=np.float32))
            obs, _, term, trunc, info = genv.step_insulin(rate)
            info.update({"unc_epistemic": unc["epistemic"], "unc_aleatoric": unc["aleatoric"], "fallback": False})
        else:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        rows.append({k: info.get(k) for k in ("time", "bg", "cgm", "insulin", "meal", "unc_epistemic", "unc_aleatoric", "fallback")})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--patients", nargs="*", default=None, help="überschreibt --split, z.B. adult child#003")
    parser.add_argument("--split", choices=["test", "train"], default="test")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    if args.patients:
        patients = expand_patients(args.patients)
    elif args.split == "test" and cfg.get("eval_patients"):
        patients = expand_patients(cfg["eval_patients"])
    else:
        patients = expand_patients(cfg["env"]["patients"])
    print(f"Evaluiere auf {len(patients)} Patienten: {patients}")
    estimator = build_estimator(cfg, GlucoseEnv(**cfg["env"]).observation_space.shape[0])
    estimator.load(os.path.join(args.run_dir, "uncertainty_model.pt"))
    model = ALGOS[cfg["agent"]["algo"].upper()].load(
        os.path.join(args.run_dir, "agent"), device=resolve_device(cfg.get("device", "auto"))
    )

    out_dir = os.path.join(args.run_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for patient in patients:
        for ep in range(args.episodes):
            seed = args.seed + ep
            traces = {m: run_episode(cfg, model, estimator, patient, seed, m) for m in ("agent+fallback", "agent", "bb")}
            for mode, df in traces.items():
                summary.append(
                    {
                        "patient": patient,
                        "episode": ep,
                        "mode": mode,
                        **episode_metrics(df.bg.tolist()),
                        "fallback_rate": float(df.fallback.mean()),
                        "epistemic_mean": float(df.unc_epistemic.mean()),
                        "aleatoric_mean": float(df.unc_aleatoric.mean()),
                    }
                )
                df.to_csv(os.path.join(out_dir, f"{patient.replace('#', '')}_ep{ep}_{mode}.csv"), index=False)
            plot(traces, os.path.join(out_dir, f"{patient.replace('#', '')}_ep{ep}.png"), patient)

    table = pd.DataFrame(summary)
    table.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(table.groupby("mode").mean(numeric_only=True).drop(columns="episode").round(3))
    print("\nTIR pro Patient:")
    print(table.pivot_table(index="patient", columns="mode", values="tir_70_180").round(3))
    print(f"\nDetails/Plots in {out_dir}")


def plot(traces: dict[str, pd.DataFrame], path: str, patient: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for mode, df in traces.items():
        t = np.arange(len(df)) * 3 / 60  # Stunden
        axes[0].plot(t, df.bg, label=mode)
        axes[1].plot(t, df.insulin, label=mode)
        axes[2].plot(t, df.unc_epistemic, label=mode)
        if mode == "agent+fallback" and df.fallback.any():
            fb = df.fallback.to_numpy(bool)
            axes[0].scatter(t[fb], df.bg[fb], s=8, c="red", zorder=5, label="Fallback aktiv")
    axes[0].axhspan(70, 180, color="green", alpha=0.08)
    axes[0].set_ylabel("BG [mg/dL]")
    axes[1].set_ylabel("Insulin [U/min]")
    axes[2].set_ylabel("epistemisch (probly)")
    axes[2].set_xlabel("Zeit [h]")
    axes[0].set_title(f"{patient}")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
