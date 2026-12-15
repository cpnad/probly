"""Gymnasium-Umgebung auf Basis des ETH T1D Exercise Model, mit Sport. Nur zum Testen trainierter Agenten gedacht.

``ETHGlucoseEnv`` ist eine Unterklasse von ``glucose_rl.env.GlucoseEnv``. Beobachtung, Aktion, Belohnung,
Abbruch, IOB/COB und Insulinmerkmal bleiben damit exakt gleich; ersetzt werden nur der Simulator, die
Patientenwerte und der BB-Regler. Was simglucose fest mitbringt, wird genauso nachgebaut:

    Takt          3 min pro Agentenschritt, darin 3 x 1 min ETH-Rechnung (``odeint``, wie im ETH-Code)
    Mahlzeiten    simglucose ``RandomScenario`` mit demselben Seed -> gleiche Mahlzeiten wie in simglucose;
                  g -> mg, Ra (Glukose im Blut) mit ``compute_Ra`` (f = 1, tau_m = 40 min)
    Pumpe         simglucose-Pumpe (Insulet), Insulin U/min -> µU/min
    Sensor        simglucose ``CGMSensor`` (Dexcom-Rauschen, Messung alle 3 min, Werte im Schritt gemittelt)
                  misst die Plasma-Glukose, optional mit Verzögerung 1. Ordnung (``sensor_delay_min``)
    BG            Plasma-Glukose G = Q1 / Vg (simglucose: Unterhaut-Glukose), Mittel über den Schritt
    BB-Regler     dieselbe Formel wie simglucose, mit den Werten aus ``patients.py``

Sport (``sport_intensity`` > 0): eine Einheit mit ``sport_minutes`` Minuten, Beginn zufällig zwischen
``sport_window`` Uhr (Seed-abhängig, eigener Zufallsstrom: Mahlzeiten und Sensorrauschen bleiben dieselben wie
ohne Sport). Weder Agent noch BB-Regler sehen den Sport.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta

import gymnasium as gym
import numpy as np
from scipy.integrate import odeint
from simglucose.actuator.pump import InsulinPump
from simglucose.analysis.risk import risk_index
from simglucose.controller.base import Action
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.scenario_gen import RandomScenario

from ..env import COB_WINDOW_MIN, IOB_WINDOW_MIN, GlucoseEnv
from .model import AC_INTENSITY, PA_glc_model, compute_Ra
from .patients import TARGET_BG, ETHPatient, build_patient, expand_eth_patients

BB_TARGET = 140.0  # Zielwert des simglucose-BBControllers

# Testbedingungen: E0 ohne Sport, E1-E3 Sport, E4 = E0 mit 10 min Sensorverzögerung
SPORT_CONDITIONS: dict[str, dict] = {
    "E0_ohne_sport": {},
    "E1_sport_30pct_60min": {"sport_intensity": 0.3, "sport_minutes": 60},
    "E2_sport_60pct_60min": {"sport_intensity": 0.6, "sport_minutes": 60},
    "E3_sport_90pct_30min": {"sport_intensity": 0.9, "sport_minutes": 30},
    "E4_sensor_verzoegert": {"sensor_delay_min": 10.0},
}


class _Clock:
    """Ersetzt ``self.sim`` von simglucose: liefert ``time`` und ``sample_time`` für ``GlucoseEnv._obs``."""

    def __init__(self, start_time: datetime, sample_time: float) -> None:
        self.start_time = start_time
        self.sample_time = sample_time
        self.minutes = 0

    @property
    def time(self) -> datetime:
        return self.start_time + timedelta(minutes=self.minutes)


class _SensorInput:
    """Was ``CGMSensor.measure`` von einem simglucose-Patienten braucht: ``t`` und ``observation.Gsub``."""

    def __init__(self, t: int, glucose: float) -> None:
        self.t = t
        self.observation = self
        self.Gsub = glucose


class ETHGlucoseEnv(GlucoseEnv):
    def __init__(
        self,
        patients: list[str] | str = "eth_all",
        sport_intensity: float = 0.0,
        sport_minutes: int = 0,
        sport_window: tuple[float, float] | list[float] = (8.0, 18.0),
        sensor_delay_min: float = 0.0,
        target_bg: float = TARGET_BG,
        **kwargs,
    ) -> None:
        super().__init__(patients="adult#001", **kwargs)  # Platzhalter, ersetzt durch die ETH-Patienten
        self.patients = expand_eth_patients(patients)
        if sport_intensity not in AC_INTENSITY:
            raise ValueError(f"sport_intensity muss eine von {sorted(AC_INTENSITY)} sein, nicht {sport_intensity!r}")
        self.sport_intensity = float(sport_intensity)
        self.sport_minutes = int(sport_minutes) if sport_intensity > 0 else 0
        self.sport_window = (float(sport_window[0]), float(sport_window[1]))
        self.sensor_delay_min = float(sensor_delay_min)
        self.target_bg = float(target_bg)
        self._patient_cache: dict[str, ETHPatient] = {}

    # ------------------------------------------------------------------ #
    # Patient / BB-Regler
    # ------------------------------------------------------------------ #
    def _get_patient(self, name: str) -> ETHPatient:
        if name not in self._patient_cache:
            self._patient_cache[name] = build_patient(name, self.target_bg)
        return self._patient_cache[name]

    @property
    def quest(self):
        return self._patient.quest

    def _bb_action(self) -> Action:
        """BB-Regler wie simglucose ``BBController._bb_policy``, mit den ETH-Therapiewerten."""
        q = self.quest
        st = self.sample_time
        if self._last_meal > 0:
            bolus = self._last_meal * st / q.CR + (self._last_cgm > 150) * (self._last_cgm - BB_TARGET) / q.CF
        else:
            bolus = 0.0
        return Action(basal=self.basal_rate, bolus=float(bolus) / st)

    # ------------------------------------------------------------------ #
    # Gymnasium-API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        s_patient, s_sensor, s_scen = (int(x) for x in self._rng.integers(0, 2**31 - 1, size=3))

        self.patient_name = (options or {}).get("patient") or str(self._rng.choice(self.patients))
        hour = int(self._rng.integers(0, 24))
        start_time = datetime(2018, 1, 1, hour, 0, 0)
        self._patient = p = self._get_patient(self.patient_name)

        self.sim = _Clock(start_time, sample_time=CGMSensor.withName(self.sensor_name).sample_time)
        self._sensor = CGMSensor.withName(self.sensor_name, seed=s_sensor)
        self._pump = InsulinPump.withName(self.pump_name)
        self._max_steps = int(self.episode_hours * 60 / self.sample_time)
        n_min = int(self._max_steps * self.sample_time) + 1

        # Mahlzeiten: dasselbe Zufallsszenario wie simglucose, Minute für Minute abgefragt
        scenario = RandomScenario(start_time=start_time, seed=s_scen)
        self._meals_g = np.array([scenario.get_action(start_time + timedelta(minutes=m)).meal for m in range(n_min)], dtype=float)
        t_meal = np.flatnonzero(self._meals_g > 0)
        self._Ra = compute_Ra(n_min, list(self._meals_g[t_meal] * 1000.0), list(t_meal), [1.0], [40.0])

        # Sport: eigener Zufallsstrom, damit Mahlzeiten und Rauschen bei allen Bedingungen gleich bleiben
        self._AC = np.zeros(n_min)
        self.sport_start_min = None
        if self.sport_minutes > 0:
            sport_rng = np.random.default_rng(s_scen)
            lo, hi = int(self.sport_window[0] * 60), int(self.sport_window[1] * 60)
            for _ in range(1000):
                offset = (int(sport_rng.integers(lo, hi + 1)) - hour * 60) % 1440
                if offset + self.sport_minutes <= n_min - 1:
                    break
            self.sport_start_min = offset
            self._AC[offset : offset + self.sport_minutes] = AC_INTENSITY[self.sport_intensity]

        # Startzustand: Insulin im Gleichgewicht der Basalrate, Glukose zufällig um den Ruhewert
        init_rng = np.random.default_rng(s_patient)
        g0 = self.target_bg * float(np.clip(init_rng.normal(1.0, 0.1), 0.7, 1.3))
        ins = p.params_ins
        ub = p.basal_rate * 1e6
        q1 = g0 * p.params["Vg"]
        self._y = np.array(
            [ub / ins["k1"], ub / (ins["k2"] + ins["k3"]), p.I_ss, p.X_ss, q1, p.params["p4"] / p.params["p5"] * q1] + [0.0] * 8
        )
        self._y_start = self._y.copy()
        self._g_sensor = g0

        self.basal_rate = p.basal_rate
        self._steps = 0
        self._last_cgm = float(self._sensor.measure(_SensorInput(0, g0)))
        self._last_meal = 0.0
        self._cgm_hist = deque([self._last_cgm] * self.history_len, maxlen=self.history_len)
        self._ins_hist = deque([self.basal_rate] * self.history_len, maxlen=self.history_len)
        n_long = int(IOB_WINDOW_MIN / self.sample_time)
        self._ins_long = deque([0.0] * n_long, maxlen=n_long)
        n_cob = int(COB_WINDOW_MIN / self.sample_time)
        self._meal_long = deque([0.0] * n_cob, maxlen=n_cob)

        info = {"patient_name": self.patient_name, "bg": g0, "cgm": self._last_cgm, "sport_start_min": self.sport_start_min}
        return self._obs(), info

    def step_insulin(self, rate: float):
        p = self._patient
        st = int(self.sample_time)
        insulin = self._pump.basal(float(rate))  # wie simglucose: Rate über die Pumpe, Bolus-Kanal 0
        cho = bg = cgm = ac = 0.0
        for _ in range(st):
            m = self.sim.minutes
            self._y = odeint(
                PA_glc_model,
                self._y,
                [0.0, 1.0],
                args=(p.params, p.params_ins, [p.Gb, p.Ib], p.weight, self._AC[m], self._Ra[m], insulin * 1e6, 0.0, None),
            )[1]
            self.sim.minutes += 1
            g = float(self._y[4] / p.params["Vg"])
            if self.sensor_delay_min > 0:
                self._g_sensor += (g - self._g_sensor) / self.sensor_delay_min
            else:
                self._g_sensor = g
            cgm += self._sensor.measure(_SensorInput(self.sim.minutes, self._g_sensor)) / st
            cho += self._meals_g[m] / st
            bg += g / st
            ac += self._AC[m] / st
        if not np.isfinite(bg):
            raise FloatingPointError(f"ETH-Modell liefert keinen gültigen Blutzucker ({self.patient_name}, Minute {self.sim.minutes})")

        self._last_cgm = float(cgm)
        self._last_meal = float(cho)
        self._cgm_hist.append(self._last_cgm)
        self._ins_hist.append(float(rate))
        self._ins_long.append(max(0.0, float(rate) - self.basal_rate))
        self._meal_long.append(self._last_meal)
        self._steps += 1

        reward = self.reward_fn(bg)
        terminated = bool(bg < self.hypo_terminate or bg > self.hyper_terminate)
        if terminated:
            reward += self.termination_penalty
        truncated = self._steps >= self._max_steps

        _, _, risk = risk_index([bg], 1)
        info = {
            "patient_name": self.patient_name,
            "bg": float(bg),
            "cgm": self._last_cgm,
            "insulin": float(rate),
            "meal": self._last_meal,
            "risk": float(risk),
            "time": self.sim.time,
            "ac": float(ac),
        }
        return self._obs(), float(reward), terminated, truncated, info

