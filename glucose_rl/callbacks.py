"""Stable-Baselines3-Callback: trainiert das probly-Modell online und loggt die Unsicherheit."""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .env import episode_metrics
from .uncertainty import UncertaintyEstimator


CSV_FIELDS = [
    "timesteps", "dyn_nll",
    "unc_epistemic_mean", "unc_aleatoric_mean", "unc_total_mean", "unc_threshold_mean",
    "fallback_mean", "bonus_mean", "env_reward_mean",
    "ep_mean_bg", "ep_tir_full_day", "ep_tir_70_180", "ep_time_below_70", "ep_time_below_54",
    "ep_time_above_180", "ep_time_above_250",
]


class UncertaintyCallback(BaseCallback):
    def __init__(
        self,
        estimator: UncertaintyEstimator,
        train_freq: int = 1_000,
        gradient_steps: int = 200,
        log_dir: str | None = None,
        verbose: int = 0,
        full_episode_len: int = 480,
    ) -> None:
        super().__init__(verbose)
        self.estimator = estimator
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.log_dir = log_dir
        self.full_episode_len = full_episode_len
        self._window: dict[str, list[float]] = defaultdict(list)
        self._episode_bg: dict[int, list[float]] = defaultdict(list)
        self._episode_metrics: list[dict[str, float]] = []
        self._csv_file = None
        self._csv_writer = None

    def _on_training_start(self) -> None:
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            self._csv_file = open(os.path.join(self.log_dir, "uncertainty_log.csv"), "w", newline="")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", np.zeros(len(infos), dtype=bool))
        for i, info in enumerate(infos):
            for key in ("unc_epistemic", "unc_aleatoric", "unc_total", "bonus", "env_reward", "unc_threshold"):
                val = info.get(key)
                if val is not None and np.isfinite(val):
                    self._window[key].append(float(val))
            self._window["fallback"].append(float(info.get("fallback", False)))
            if "bg" in info:
                self._episode_bg[i].append(info["bg"])
            if dones[i] and self._episode_bg[i]:
                self._episode_metrics.append(episode_metrics(self._episode_bg[i], self.full_episode_len))
                self._episode_bg[i] = []

        if self.num_timesteps % self.train_freq < max(1, self.training_env.num_envs):
            self._update_model()
        return True

    def _update_model(self) -> None:
        loss = self.estimator.train(self.gradient_steps)
        if loss is None:
            return
        self.estimator.refresh_reference()

        row: dict[str, float] = {"timesteps": self.num_timesteps, "dyn_nll": loss}
        for key, vals in self._window.items():
            if vals:
                row[f"{key}_mean"] = float(np.mean(vals))
        if self._episode_metrics:
            for key in self._episode_metrics[0]:
                row[f"ep_{key}"] = float(np.mean([m[key] for m in self._episode_metrics]))

        for key, val in row.items():
            if key != "timesteps":
                prefix = "clinical" if key.startswith("ep_") else "uncertainty"
                self.logger.record(f"{prefix}/{key}", val)

        if self._csv_file is not None:
            if self._csv_writer is None:
                self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
                self._csv_writer.writeheader()
            self._csv_writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            self._csv_file.flush()

        if self.verbose:
            print(
                f"[probly] t={self.num_timesteps} nll={loss:.3f} "
                f"epi={row.get('unc_epistemic_mean', float('nan')):.4f} "
                f"fallback={row.get('fallback_mean', 0):.1%} "
                f"TIR={row.get('ep_tir_70_180', float('nan')):.1%} (Tag: {row.get('ep_tir_full_day', float('nan')):.1%})"
            )
        self._window.clear()
        self._episode_metrics.clear()

    def _on_training_end(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
