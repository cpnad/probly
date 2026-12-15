"""Neue Testbedingungen ("Distribution Shift") für die Glukose-Umgebung - nur für Tests, nicht fürs Training.

Bedingungen (``SHIFTS``):
    S0_normal         wie im Training (nur die ungesehenen Testpatienten)
    S1_mahlzeit_x1.5  alle Mahlzeiten 50 % größer
    S2_unangekuendigt Mahlzeiten nicht angekündigt: Agent UND BB-Regler sehen keine Kohlenhydrate (Meal=0, COB=0)
    S3_sensor_rauschen zusätzliches CGM-Rauschen, N(0, 15 mg/dL) pro Messung
    S4a_sensitiv_x1.3 Insulinempfindlichkeit +30 % (wirkt wie Sport): Vmx und kp3 des Patienten x1.3
    S4b_resistent_x0.7 Insulinempfindlichkeit -30 % (wirkt wie Krankheit): Vmx und kp3 x0.7

Der BB-Regler weiß von den Änderungen nichts (er nutzt die normalen Therapieparameter), genau wie der Agent.
"""

from __future__ import annotations

import numpy as np

from .env import GlucoseEnv

SHIFTS: dict[str, dict] = {
    "S0_normal": {},
    "S1_mahlzeit_x1.5": {"meal_scale": 1.5},
    "S2_unangekuendigt": {"hide_meals": True},
    "S3_sensor_rauschen": {"cgm_noise_sd": 15.0},
    "S4a_sensitiv_x1.3": {"insulin_sensitivity": 1.3},
    "S4b_resistent_x0.7": {"insulin_sensitivity": 0.7},
}


class ShiftedGlucoseEnv(GlucoseEnv):
    def __init__(
        self,
        *args,
        meal_scale: float = 1.0,
        hide_meals: bool = False,
        cgm_noise_sd: float = 0.0,
        insulin_sensitivity: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.meal_scale = meal_scale
        self.hide_meals = hide_meals
        self.cgm_noise_sd = cgm_noise_sd
        self.insulin_sensitivity = insulin_sensitivity

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._noise_rng = np.random.default_rng(None if seed is None else seed + 777)
        if self.insulin_sensitivity != 1.0:
            p = self.sim.patient._params.copy()
            p["Vmx"] *= self.insulin_sensitivity
            p["kp3"] *= self.insulin_sensitivity
            self.sim.patient._params = p
        if self.meal_scale != 1.0:
            scen = self.sim.scenario
            orig = scen.get_action
            scale = self.meal_scale
            scen.get_action = lambda t: (lambda a: a._replace(meal=a.meal * scale))(orig(t))
        if self.cgm_noise_sd > 0:
            self._add_noise_to_last()
            self._cgm_hist.clear()
            self._cgm_hist.extend([self._last_cgm] * self.history_len)
            obs = self._obs()
        return obs, info

    def _add_noise_to_last(self) -> None:
        noisy = self._last_cgm + self._noise_rng.normal(0.0, self.cgm_noise_sd)
        self._last_cgm = float(np.clip(noisy, 39.0, 400.0))  # Messbereich wie simglucose-Sensoren

    def step_insulin(self, rate: float):
        obs, reward, terminated, truncated, info = super().step_insulin(rate)
        changed = False
        if self.cgm_noise_sd > 0:
            self._add_noise_to_last()
            self._cgm_hist[-1] = self._last_cgm
            info["cgm"] = self._last_cgm
            changed = True
        if self.hide_meals:
            self._last_meal = 0.0  # weder Agent (Meal, COB) noch BB-Regler sehen die Mahlzeit
            self._meal_long[-1] = 0.0
            changed = True
        if changed:
            obs = self._obs()
        return obs, reward, terminated, truncated, info
