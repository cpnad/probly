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

Diskrete Variante (``action_type="discrete"``), Aktionsraum MultiDiscrete([n_basal, n_bolus]):
    a[0] Index in ``basal_levels`` Stufen:  basal = Basalrate_Patient * max_basal_multiplier ** u,
                     u gleichmäßig in [-1, 1] (7 Stufen -> 1/5, 1/2.9, 1/1.7, 1, 1.7, 2.9, 5-fach)
    a[1] Index in ``bolus_levels_carbs``:   bolus = bolus_levels_carbs[a[1]] / CR_Patient   [U]
                     (Standard: 0, 10, 20, 35, 50 g KH-Äquivalent; Stufe 0 = kein Bolus)
    Basal- und Bolus-Bereich sind damit identisch zur kontinuierlichen Variante, nur gerastert.
    Mit ``learn_bolus=False`` ist der Aktionsraum Discrete(n_basal).
    ``discrete_layout="flat"`` fasst beide Indizes zu einer Liste zusammen: Discrete(n_basal * n_bolus),
    Aktion i -> (Basal i // n_bolus, Bolus i % n_bolus). Das braucht DQN, das nur eine Auswahlliste kann.

    ``start_distribution`` gleicht das Startverhalten an die kontinuierliche Variante an. Dort sorgt die
    Totzone dafür, dass zufällige Aktionen meist KEINEN Bolus geben; ohne Angleichung wären bei diskreten
    Stufen 4 von 5 Zufallsaktionen ein Bolus. Mit "gaussian" (Startpolicy von PPO kontinuierlich, N(0,1))
    oder "uniform" (Zufallsaktionen von SAC, U(-1,1)) wird genau diese kontinuierliche Verteilung durch
    dieselbe Insulin-Umrechnung geschickt und auf die nächste Stufe gerundet (siehe ``start_level_probs``).
    Genutzt für die DQN-Erkundung (``action_space.sample()``) und die PPO-Startpolicy
    (``factory.align_discrete_ppo_start``).

Beobachtung (alles normiert):
    - CGM-Verlauf und Insulin-Verlauf der letzten ``history_len`` Schritte
    - Insulin on Board (IOB) und Carbs on Board (COB)
    - Tageszeit als sin/cos
    - optional: aktuelle Mahlzeit ("Meal Announcement")
    - optional: Patientenparameter (CR, CF, TDI, Alter) aus der Therapieeinstellung
"""

from __future__ import annotations

import math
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


class WeightedDiscrete(gym.spaces.Discrete):
    """Discrete-Raum, dessen ``sample()`` nach festen Wahrscheinlichkeiten zieht (für die DQN-Erkundung)."""

    def __init__(self, n: int, probs: np.ndarray | None = None, seed=None) -> None:
        super().__init__(n, seed=seed)
        self.probs = None if probs is None else np.asarray(probs, dtype=np.float64) / np.sum(probs)

    def sample(self, mask=None):
        if self.probs is None or mask is not None:
            return super().sample(mask)
        return self.dtype.type(self.start + int(self.np_random.choice(self.n, p=self.probs)))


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
        action_type: str = "continuous",
        basal_levels: int = 7,
        bolus_levels_carbs: list[float] | tuple[float, ...] = (0.0, 10.0, 20.0, 35.0, 50.0),
        discrete_layout: str = "multi",
        start_distribution: str | None = None,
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
        if action_type not in ("continuous", "discrete"):
            raise ValueError(f"action_type muss 'continuous' oder 'discrete' sein, nicht {action_type!r}")
        self.action_type = action_type
        # Basal-Stufen als Exponent u in [-1, 1] -> identischer Bereich wie kontinuierlich
        self.basal_exponents = np.linspace(-1.0, 1.0, basal_levels) if basal_levels > 1 else np.zeros(1)
        self.bolus_levels_carbs = np.asarray(bolus_levels_carbs, dtype=np.float64)
        if discrete_layout not in ("multi", "flat"):
            raise ValueError(f"discrete_layout muss 'multi' oder 'flat' sein, nicht {discrete_layout!r}")
        self.discrete_layout = discrete_layout
        self.start_distribution = start_distribution
        self.pump_name = pump

        self._bb = BBController()
        self._quest = self._bb.quest.set_index("Name")
        self._rng = np.random.default_rng(seed)

        obs_dim = 2 * history_len + 2 + 2 + int(meal_announcement) + 4 * int(patient_features)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        if action_type == "continuous":
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2 if learn_bolus else 1,), dtype=np.float32)
        elif learn_bolus and discrete_layout == "flat":
            n = len(self.basal_exponents) * len(self.bolus_levels_carbs)
            probs = None
            if start_distribution is not None:
                basal_p, bolus_p = self.start_level_probs()
                probs = np.outer(basal_p, bolus_p).ravel()
            self.action_space = WeightedDiscrete(n, probs=probs)
        elif learn_bolus:
            self.action_space = gym.spaces.MultiDiscrete([len(self.basal_exponents), len(self.bolus_levels_carbs)])
        else:
            self.action_space = gym.spaces.Discrete(len(self.basal_exponents))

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
        if self.action_type == "discrete":
            return self._discrete_action_to_rate(action)
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        rate = self.basal_rate * self.max_basal_multiplier ** a[0]
        if self.learn_bolus:
            frac = max(0.0, (a[1] - self.bolus_deadzone) / (1.0 - self.bolus_deadzone))
            bolus_units = frac * self.max_bolus_carbs / self.quest.CR
            rate += bolus_units / self.sample_time
        else:
            rate += self._bb_action().bolus
        return float(rate)

    def start_level_probs(self) -> tuple[np.ndarray, np.ndarray]:
        """Kontinuierliche Startverteilung, auf die diskreten Stufen gerundet -> (P(Basal-Stufe), P(Bolus-Stufe)).

        Eine Aktion a in [-1, 1] wird wie in der kontinuierlichen Variante umgerechnet (Basal-Exponent a,
        Bolus mit Totzone) und der nächsten Stufe zugeordnet. Werte außerhalb [-1, 1] werden wie dort
        abgeschnitten, ihre Wahrscheinlichkeit landet also auf den äußersten Stufen.
        """
        if self.start_distribution not in ("gaussian", "uniform"):
            raise ValueError(f"start_distribution muss 'gaussian', 'uniform' oder null sein, nicht {self.start_distribution!r}")
        grid = np.linspace(-1.0, 1.0, 20001)
        if self.start_distribution == "uniform":
            w = np.ones_like(grid)
        else:
            w = np.exp(-0.5 * grid**2)
            w /= w.sum()
            tail = 0.5 * math.erfc(1.0 / math.sqrt(2.0))  # P(a > 1) = P(a < -1) bei N(0, 1)
            w *= 1.0 - 2.0 * tail
            w[0] += tail
            w[-1] += tail
        w = w / w.sum()

        basal_idx = np.abs(grid[:, None] - self.basal_exponents[None, :]).argmin(1)
        basal_p = np.bincount(basal_idx, weights=w, minlength=len(self.basal_exponents))
        grams = np.clip((grid - self.bolus_deadzone) / (1.0 - self.bolus_deadzone), 0.0, None) * self.max_bolus_carbs
        bolus_idx = np.abs(grams[:, None] - self.bolus_levels_carbs[None, :]).argmin(1)
        bolus_p = np.bincount(bolus_idx, weights=w, minlength=len(self.bolus_levels_carbs))
        eps = 1e-6  # keine Stufe ganz ausschließen, damit der Agent sie noch lernen kann
        basal_p, bolus_p = basal_p + eps, bolus_p + eps
        return basal_p / basal_p.sum(), bolus_p / bolus_p.sum()

    def _discrete_action_to_rate(self, action) -> float:
        idx = np.asarray(action).astype(np.int64).reshape(-1)
        if self.learn_bolus and self.discrete_layout == "flat":
            idx = np.array(divmod(int(idx[0]), len(self.bolus_levels_carbs)))
        rate = self.basal_rate * self.max_basal_multiplier ** self.basal_exponents[idx[0]]
        if self.learn_bolus:
            bolus_units = self.bolus_levels_carbs[idx[1]] / self.quest.CR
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


def episode_metrics(bgs: list[float], full_len: int = 480) -> dict[str, float]:
    """Klinische Standardkennzahlen für einen Blutzuckerverlauf.

    Die Anteile (tir_70_180, time_below_70, ...) beziehen sich auf die überlebte Zeit.
    ``tir_full_day`` bezieht sich auf den ganzen Tag (``full_len`` Schritte): Bricht die Episode
    wegen Unter-/Überzucker ab, zählt die restliche Zeit als NICHT im Zielbereich. Nur so sind
    Agenten vergleichbar, die unterschiedlich lange überleben.
    """
    bg = np.asarray(bgs)
    in_range = (bg >= 70) & (bg <= 180)
    return {
        "mean_bg": float(bg.mean()),
        "tir_full_day": float(in_range.sum() / max(full_len, len(bg))),
        "tir_70_180": float(np.mean(in_range)),
        "time_below_70": float(np.mean(bg < 70)),
        "time_below_54": float(np.mean(bg < 54)),
        "time_above_180": float(np.mean(bg > 180)),
        "time_above_250": float(np.mean(bg > 250)),
    }
