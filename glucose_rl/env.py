"""Gymnasium-Umgebung für die Glukose-Regelung auf Basis von simglucose.

Der mitgelieferte ``T1DSimGymnaisumEnv`` von simglucose hängt am alten ``gym 0.9.4``
und stürzt bei Array-Aktionen (wie SB3 sie liefert) ab. Deshalb bauen wir die
Umgebung hier direkt auf dem simglucose-Kernsimulator auf.

Aktion (je in [-1, 1]):
    a[0] Basalrate:  basal = Basalrate_Patient * max_basal_multiplier ** a[0]
                     (a=0 -> normale Basalrate, a=-1 -> 1/5, a=+1 -> 5-fach)
    a[1] Bolus:      bolus = max(0, (a[1]-d)/(1-d)) * max_bolus_carbs / CR_Patient   [U]
                     (a[1] <= d = bolus_deadzone -> kein Bolus; die Totzone verhindert, dass
                     zufällige Aktionen zu Beginn des Trainings ständig Boli abgeben)
    Mit ``learn_bolus=False`` gibt es nur a[0] und der Bolus kommt aus der Basal-Bolus-Formel.

Beobachtung (alles normiert):
    - CGM-Verlauf und Insulin-Verlauf der letzten ``history_len`` Schritte
    - Insulin on Board (IOB) und Carbs on Board (COB)
    - Tageszeit als sin/cos
    - optional: aktuelle Mahlzeit ("Meal Announcement")
    - optional: Patientenparameter (CR, CF, TDI, Alter) aus der Therapieeinstellung
"""

from __future__ import annotations

import re
import warnings
from collections import deque
from datetime import datetime

import gymnasium as gym
import numpy as np

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

from simglucose.actuator.pump import InsulinPump  # noqa: E402
from simglucose.analysis.risk import risk_index  # noqa: E402
from simglucose.controller.base import Action  # noqa: E402
from simglucose.controller.basal_bolus_ctrller import BBController  # noqa: E402
from simglucose.patient.t1dpatient import T1DPatient  # noqa: E402
from simglucose.sensor.cgm import CGMSensor  # noqa: E402
from simglucose.simulation.env import T1DSimEnv  # noqa: E402
from simglucose.simulation.scenario_gen import RandomScenario  # noqa: E402

BG_CENTER = 140.0  # mg/dL, Normierungszentrum
BG_SCALE = 100.0
IOB_WINDOW_MIN = 240  # Insulinwirkdauer ~4 h
COB_WINDOW_MIN = 180  # Kohlenhydrataufnahme ~3 h

GROUPS = ("child", "adolescent", "adult")
ALL_PATIENTS = [f"{g}#{i:03d}" for g in GROUPS for i in range(1, 11)]


def expand_patients(spec: str | list[str]) -> list[str]:
    """Patientenangaben auflösen.

    Erlaubt: konkrete Namen ("adult#001"), Gruppen ("adult", "child"), "all",
    Bereiche ("adult#001-005") und Ausschlüsse mit "-" davor ("-adult#003").
    """
    items = [spec] if isinstance(spec, str) else list(spec)
    result: list[str] = []
    excluded: set[str] = set()
    for item in items:
        target = excluded if item.startswith("-") else None
        item = item.lstrip("-")
        if item == "all":
            names = ALL_PATIENTS
        elif item in GROUPS:
            names = [p for p in ALL_PATIENTS if p.startswith(item + "#")]
        elif m := re.fullmatch(r"(\w+)#(\d{3})-(\d{3})", item):
            names = [f"{m[1]}#{i:03d}" for i in range(int(m[2]), int(m[3]) + 1)]
        else:
            names = [item]
        for n in names:
            if n not in ALL_PATIENTS:
                raise ValueError(f"Unbekannter Patient: {n!r}")
            if target is not None:
                excluded.add(n)
            elif n not in result:
                result.append(n)
    return [p for p in result if p not in excluded]


def normalize_bg(bg: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(bg) - BG_CENTER) / BG_SCALE


# --------------------------------------------------------------------------- #
# Reward-Funktionen (bekommen den echten Blutzucker BG in mg/dL)
# --------------------------------------------------------------------------- #
def reward_tir(bg: float) -> float:
    """Zeit im Zielbereich: +1 bei 70-180 mg/dL, sonst Strafe (Hypo deutlich stärker)."""
    if 70 <= bg <= 180:
        return 1.0
    if bg < 54:
        return -3.0
    if bg < 70:
        return -1.0
    if bg > 250:
        return -0.5
    return 0.0


def reward_risk(bg: float) -> float:
    """Negativer Kovatchev-Risikoindex, grob auf [-1, 0] skaliert."""
    _, _, risk = risk_index([bg], 1)
    return -float(risk) / 100.0


REWARD_FUNCTIONS = {"tir": reward_tir, "risk": reward_risk}


class GlucoseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        patients: list[str] | str = "adolescent#001",
        episode_hours: float = 24.0,
        history_len: int = 12,
        reward: str = "tir",
        learn_bolus: bool = True,
        meal_announcement: bool = True,
        patient_features: bool = True,
        max_basal_multiplier: float = 5.0,
        max_bolus_carbs: float = 100.0,
        bolus_deadzone: float = 0.0,
        hypo_terminate: float = 40.0,
        hyper_terminate: float = 500.0,
        termination_penalty: float = -10.0,
        sensor: str = "Dexcom",
        pump: str = "Insulet",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.patients = expand_patients(patients)
        self.episode_hours = episode_hours
        self.history_len = history_len
        self.reward_fn = REWARD_FUNCTIONS[reward]
        self.learn_bolus = learn_bolus
        self.meal_announcement = meal_announcement
        self.patient_features = patient_features
        self.max_basal_multiplier = max_basal_multiplier
        self.max_bolus_carbs = max_bolus_carbs
        self.bolus_deadzone = bolus_deadzone
        self.hypo_terminate = hypo_terminate
        self.hyper_terminate = hyper_terminate
        self.termination_penalty = termination_penalty
        self.sensor_name = sensor
        self.pump_name = pump

        self._bb = BBController()
        self._quest = self._bb.quest.set_index("Name")
        self._rng = np.random.default_rng(seed)

        obs_dim = 2 * history_len + 2 + 2 + int(meal_announcement) + 4 * int(patient_features)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2 if learn_bolus else 1,), dtype=np.float32)

        self.sim: T1DSimEnv | None = None

    # ------------------------------------------------------------------ #
    # Patient / Insulin-Hilfsfunktionen
    # ------------------------------------------------------------------ #
    @property
    def sample_time(self) -> float:
        return self.sim.sample_time

    @property
    def quest(self):
        """Therapieparameter des aktuellen Patienten: CR [g/U], CF [mg/dL/U], TDI [U], Age."""
        return self._quest.loc[self.patient_name]

    def action_to_rate(self, action) -> float:
        """Agenten-Aktion -> Insulinrate (U/min), inkl. Bolus."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        rate = self.basal_rate * self.max_basal_multiplier ** a[0]
        if self.learn_bolus:
            frac = max(0.0, (a[1] - self.bolus_deadzone) / (1.0 - self.bolus_deadzone))
            bolus_units = frac * self.max_bolus_carbs / self.quest.CR
            rate += bolus_units / self.sample_time
        else:
            rate += self._bb_action().bolus
        return float(rate)

    def planned_rate(self, action) -> float:
        """Insulinrate (U/min), die für eine Agenten-Aktion tatsächlich abgegeben würde."""
        return self.action_to_rate(action)

    def insulin_feature(self, rate: float) -> float:
        """Normiertes Insulinmerkmal (log, da Boli ~100x größer als die Basalrate sein können)."""
        return float(np.log1p(rate / self.basal_rate) - np.log(2.0))

    def _bb_action(self) -> Action:
        return self._bb._bb_policy(self.patient_name, self._last_meal, self._last_cgm, self.sample_time)

    def bb_rate(self) -> float:
        """Komplette Insulinrate des BBControllers (Basal + Bolus) - für Fallback und Baseline."""
        act = self._bb_action()
        return float(act.basal + act.bolus)

    def _on_board(self, hist: deque, window_min: float) -> float:
        """Linear abklingende Summe (IOB/COB) über das Wirkfenster."""
        vals = np.asarray(hist)[::-1]  # neuester zuerst
        age = np.arange(len(vals)) * self.sample_time
        weights = np.clip(1.0 - age / window_min, 0.0, 1.0)
        return float(np.sum(vals * weights) * self.sample_time)

    def _obs(self) -> np.ndarray:
        q = self.quest
        cgm = normalize_bg(np.array(self._cgm_hist))
        ins = [self.insulin_feature(r) for r in self._ins_hist]
        iob = self._on_board(self._ins_long, IOB_WINDOW_MIN) / (q.TDI / 4.0)
        cob = self._on_board(self._meal_long, COB_WINDOW_MIN) / 50.0
        minutes = self.sim.time.hour * 60 + self.sim.time.minute
        phase = 2 * np.pi * minutes / 1440.0
        parts = [cgm, ins, [iob, cob], [np.sin(phase), np.cos(phase)]]
        if self.meal_announcement:
            parts.append([self._last_meal * self.sample_time / 50.0])  # g pro Schritt / 50 g
        if self.patient_features:
            parts.append([q.CR / 25.0, q.CF / 45.0, q.TDI / 70.0, q.Age / 70.0])
        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Gymnasium-API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        s_patient, s_sensor, s_scen = (int(x) for x in self._rng.integers(0, 2**31 - 1, size=3))

        self.patient_name = (options or {}).get("patient") or str(self._rng.choice(self.patients))
        hour = int(self._rng.integers(0, 24))
        start_time = datetime(2018, 1, 1, hour, 0, 0)

        patient = T1DPatient.withName(self.patient_name, random_init_bg=True, seed=s_patient)
        sensor = CGMSensor.withName(self.sensor_name, seed=s_sensor)
        pump = InsulinPump.withName(self.pump_name)
        scenario = RandomScenario(start_time=start_time, seed=s_scen)
        self.sim = T1DSimEnv(patient, sensor, pump, scenario)
        step = self.sim.reset()

        self.basal_rate = float(self._bb._bb_policy(self.patient_name, 0, BG_CENTER, self.sample_time).basal)
        self._steps = 0
        self._max_steps = int(self.episode_hours * 60 / self.sample_time)
        self._last_cgm = float(step.observation.CGM)
        self._last_meal = 0.0
        self._cgm_hist = deque([self._last_cgm] * self.history_len, maxlen=self.history_len)
        self._ins_hist = deque([self.basal_rate] * self.history_len, maxlen=self.history_len)
        n_long = int(IOB_WINDOW_MIN / self.sample_time)
        self._ins_long = deque([0.0] * n_long, maxlen=n_long)  # nur Bolus-Anteil über Basal zählt als IOB
        self._meal_long = deque([0.0] * int(COB_WINDOW_MIN / self.sample_time), maxlen=int(COB_WINDOW_MIN / self.sample_time))

        info = {"patient_name": self.patient_name, "bg": float(step.info["bg"]), "cgm": self._last_cgm}
        return self._obs(), info

    def step(self, action):
        return self.step_insulin(self.planned_rate(action))

    def step_insulin(self, rate: float):
        """Führt einen Schritt mit einer direkten Insulinrate (U/min) aus.

        Wird vom Sicherheits-Fallback genutzt, um die Aktion des BBControllers einzuspeisen.
        """
        step = self.sim.step(Action(basal=float(rate), bolus=0.0), reward_fun=lambda _: 0.0)
        bg = float(step.info["bg"])
        self._last_cgm = float(step.observation.CGM)
        self._last_meal = float(step.info["meal"])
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

        info = {
            "patient_name": self.patient_name,
            "bg": bg,
            "cgm": self._last_cgm,
            "insulin": float(rate),
            "meal": self._last_meal,
            "risk": float(step.info["risk"]),
            "time": step.info["time"],
        }
        return self._obs(), float(reward), terminated, truncated, info


def episode_metrics(bgs: list[float]) -> dict[str, float]:
    """Klinische Standardkennzahlen für einen Blutzuckerverlauf."""
    bg = np.asarray(bgs)
    return {
        "mean_bg": float(bg.mean()),
        "tir_70_180": float(np.mean((bg >= 70) & (bg <= 180))),
        "time_below_70": float(np.mean(bg < 70)),
        "time_below_54": float(np.mean(bg < 54)),
        "time_above_180": float(np.mean(bg > 180)),
        "time_above_250": float(np.mean(bg > 250)),
    }
