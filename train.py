"""RL-Agent auf simglucose trainieren, mit probly-Unsicherheit (Bonus, Fallback, Monitoring).

Beispiele:
    python train.py                                   # configs/default.yaml
    python train.py --config configs/ppo_dropout.yaml
    python train.py --timesteps 20000 --set uncertainty.method=dropout influence.bonus_beta=0.1
"""

from __future__ import annotations

import argparse
import difflib
import os
import shutil
from datetime import datetime

import yaml
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from glucose_rl.callbacks import UncertaintyCallback
from glucose_rl.factory import build_training, load_config
from glucose_rl.tb_logging import make_logger


def apply_overrides(cfg: dict, overrides: list[str]) -> None:
    """``a.b=wert``-Overrides von der Kommandozeile (Wert wird als YAML geparst)."""
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            if p not in node:
                raise SystemExit(f"--set {item}: unbekannter Abschnitt {p!r}{_hint(p, node)}")
            node = node[p]
        if leaf not in node:
            raise SystemExit(f"--set {item}: unbekannter Schlüssel {leaf!r}{_hint(leaf, node)}")
        node[leaf] = yaml.safe_load(value)


def _hint(name: str, options) -> str:
    match = difflib.get_close_matches(name, list(options), n=1)
    return f" - meintest du {match[0]!r}?" if match else f" (vorhanden: {', '.join(options)})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--set", nargs="*", default=[], help="Overrides, z.B. influence.bonus_beta=0.1")
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_overrides(cfg, args.set)
    if args.timesteps is not None:
        cfg["total_timesteps"] = args.timesteps

    run_dir = os.path.join("runs", f"{cfg['run_name']}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    model, vec_env, estimator = build_training(cfg, run_dir)
    model.set_logger(make_logger(run_dir, tensorboard_details=cfg.get("tensorboard_details", True)))

    callbacks = CallbackList(
        [
            UncertaintyCallback(
                estimator,
                train_freq=cfg["uncertainty"]["train_freq"],
                gradient_steps=cfg["uncertainty"]["gradient_steps"],
                log_dir=run_dir,
                verbose=1,
                full_episode_len=int(cfg["env"]["episode_hours"] * 60 / 3),  # Dexcom-Sensor: alle 3 min
            ),
            CheckpointCallback(save_freq=max(cfg["total_timesteps"] // 5, 1), save_path=f"{run_dir}/checkpoints"),
        ]
    )

    print(f"Training: {cfg['agent']['algo']} + probly-{cfg['uncertainty']['method']} -> {run_dir}")
    model.learn(total_timesteps=cfg["total_timesteps"], callback=callbacks, log_interval=1)

    model.save(os.path.join(run_dir, "agent"))
    estimator.save(os.path.join(run_dir, "uncertainty_model.pt"))
    shutil.copy(args.config, os.path.join(run_dir, "config_source.yaml"))
    vec_env.close()
    print(f"Fertig. Ergebnisse in {run_dir}  (TensorBoard: tensorboard --logdir {run_dir})")


if __name__ == "__main__":
    main()
