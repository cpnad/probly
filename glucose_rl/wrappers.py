"""Gymnasium-Wrapper, der die probly-Unsicherheit in das RL-Training einspeist.

Pro Schritt:
  1. Aus (Beobachtung, geplanter Insulinrate) schätzt das Dynamikmodell die
     aleatorische und epistemische Unsicherheit (probly).
  2. Sicherheits-Fallback: Ist die epistemische Unsicherheit über der Schwelle,
     gibt der Basal-Bolus-Regler (BBController) das Insulin statt des Agenten.
  3. Explorations-Bonus: Handelt der Agent selbst, wird der Reward um
     beta * (normierte epistemische Unsicherheit) erhöht.
  4. Monitoring: Alle Werte landen in ``info`` und werden vom Callback geloggt.
  5. Der tatsächlich ausgeführte Übergang wird im Puffer des Dynamikmodells
     gespeichert, damit es online weiterlernt.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .env import GlucoseEnv
from .uncertainty import UncertaintyEstimator


@dataclass
class InfluenceConfig:
    warmup_steps: int = 5_000  # erst ab hier beeinflusst die Unsicherheit das Training
    # Explorations-Bonus
    exploration_bonus: bool = True
    bonus_beta: float = 0.05
    bonus_clip: float = 3.0  # max. normierte Unsicherheit
    bonus_decay_steps: int = 0  # >0: beta fällt linear auf 0 bis zu diesem Schritt
    # Sicherheits-Fallback
    safety_fallback: bool = True
    fallback_quantile: float = 0.95  # Schwelle = Quantil der Referenz-Unsicherheit
    fallback_threshold: float | None = None  # feste Schwelle (überschreibt das Quantil)
    fallback_penalty: float = 0.0  # optionale Strafe, wenn der Fallback eingreifen musste
    fallback_until_step: int | None = None  # nur Training: Fallback ab diesem Schritt aus ("Stützräder"); None = immer


class UncertaintyWrapper(gym.Wrapper):
    def __init__(self, env: GlucoseEnv, estimator: UncertaintyEstimator, cfg: InfluenceConfig, train_mode: bool = True):
        super().__init__(env)
        self.estimator = estimator
        self.cfg = cfg
        self.train_mode = train_mode  # False bei der Evaluation: kein Bonus, keine neuen Daten
        self.global_step = 0
        self._obs = None

    @property
    def glucose_env(self) -> GlucoseEnv:
        return self.env.unwrapped  # type: ignore[return-value]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def _beta(self) -> float:
        if self.cfg.bonus_decay_steps <= 0:
            return self.cfg.bonus_beta
        frac = max(0.0, 1.0 - self.global_step / self.cfg.bonus_decay_steps)
        return self.cfg.bonus_beta * frac

    def step(self, action):
        genv = self.glucose_env
        obs = self._obs
        cgm_before = genv._last_cgm

        planned = genv.planned_rate(action)
        act_feat = np.array([genv.insulin_feature(planned)], dtype=np.float32)

        active = self.estimator.is_ready and (self.global_step >= self.cfg.warmup_steps or not self.train_mode)
        unc = {"total": np.nan, "aleatoric": np.nan, "epistemic": np.nan}
        if self.estimator.is_ready:
            unc = self.estimator.quantify_single(obs, act_feat)

        ref_mean, ref_q = self.estimator.reference_stats(self.cfg.fallback_quantile)
        threshold = self.cfg.fallback_threshold if self.cfg.fallback_threshold is not None else ref_q

        # --- Sicherheits-Fallback ----------------------------------------
        fallback_allowed = not (
            self.train_mode and self.cfg.fallback_until_step is not None and self.global_step >= self.cfg.fallback_until_step
        )
        fallback = bool(self.cfg.safety_fallback and fallback_allowed and active and unc["epistemic"] > threshold)
        rate = genv.bb_rate() if fallback else planned
        next_obs, reward, terminated, truncated, info = genv.step_insulin(rate)

        # --- Explorations-Bonus ------------------------------------------
        bonus = 0.0
        if self.train_mode and self.cfg.exploration_bonus and active and not fallback:
            norm_epi = unc["epistemic"] / max(ref_mean, 1e-12)
            bonus = self._beta() * float(np.clip(norm_epi, 0.0, self.cfg.bonus_clip))
        if fallback and self.train_mode:
            reward += self.cfg.fallback_penalty

        # --- Daten für das Dynamikmodell ---------------------------------
        if self.train_mode:
            exec_feat = np.array([genv.insulin_feature(rate)], dtype=np.float32)
            self.estimator.add_transition(obs, exec_feat, cgm_before, genv._last_cgm)

        info.update(
            {
                "unc_total": unc["total"],
                "unc_aleatoric": unc["aleatoric"],
                "unc_epistemic": unc["epistemic"],
                "unc_threshold": threshold,
                "fallback": fallback,
                "bonus": bonus,
                "env_reward": reward,
            }
        )
        self._obs = next_obs
        self.global_step += 1
        return next_obs, reward + bonus, terminated, truncated, info