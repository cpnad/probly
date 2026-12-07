"""Einheitliche Schnittstelle für alle Testumgebungen.

Jede Umgebung liefert flache float32-Beobachtungen und diskrete Aktionen:

    env = make_env("cartpole")
    obs = env.reset(seed=0)                          # np.ndarray (obs_dim,)
    obs, reward, terminated, truncated = env.step(a)

Verfügbare Namen stehen in ENVS. Jede Umgebung hat drei Budgets (Umgebungsschritte):
    smoke  läuft nur durch (für Tests)
    short  erste Lernsignale, wenige Minuten
    long   für echte Vergleiche
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np


class Env(Protocol):
    name: str
    obs_dim: int
    n_actions: int
    max_episode_steps: int

    def reset(self, seed: int) -> np.ndarray: ...
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]: ...


# ---------------------------------------------------------------- bsuite Deep Sea
class DeepSeaEnv:
    def __init__(self, size: int, mapping_seed: int = 42):
        from bsuite.environments.deep_sea import DeepSea

        self._env = DeepSea(size=size, deterministic=True, randomize_actions=True, mapping_seed=mapping_seed)
        self.name = f"deepsea{size}"
        self.size = size
        self.obs_dim = size * size
        self.n_actions = 2
        self.max_episode_steps = size

    def reset(self, seed: int) -> np.ndarray:
        return self._env.reset().observation.flatten()

    def step(self, action: int):
        ts = self._env.step(int(action))
        return ts.observation.flatten(), float(ts.reward), ts.last(), False


# ---------------------------------------------------------------- Gymnasium
class GymEnv:
    def __init__(self, env_id: str, max_episode_steps: int | None = None, **kwargs):
        import gymnasium as gym

        self._env = gym.make(env_id, max_episode_steps=max_episode_steps, **kwargs)
        self.name = env_id
        self.obs_dim = int(np.prod(self._env.observation_space.shape))
        self.n_actions = int(self._env.action_space.n)
        self.max_episode_steps = self._env.spec.max_episode_steps or 10_000

    def reset(self, seed: int) -> np.ndarray:
        obs, _ = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32).ravel()

    def step(self, action: int):
        obs, r, term, trunc, _ = self._env.step(int(action))
        return np.asarray(obs, dtype=np.float32).ravel(), float(r), bool(term), bool(trunc)


# ---------------------------------------------------------------- JAXtari (Atari in JAX)
class JaxtariEnv:
    """Objektbasierte Beobachtungen (Positionen, Größen usw.) statt Pixel; Belohnung auf {-1,0,1} begrenzt.

    Braucht einmalig Sprites: `python -m jaxtari.install_sprites`.
    """

    def __init__(self, game: str, max_episode_steps: int = 2000, frame_stack: int = 2):
        import jax
        import jaxtari
        from jaxtari.wrappers import (
            AtariWrapper,
            FlattenObservationWrapper,
            NormalizeObservationWrapper,
            ObjectCentricWrapper,
        )

        base = AtariWrapper(jaxtari.make(game))
        env = NormalizeObservationWrapper(
            FlattenObservationWrapper(ObjectCentricWrapper(base, frame_stack_size=frame_stack))
        )
        self._jax = jax
        self._reset = jax.jit(env.reset)
        self._step = jax.jit(env.step)
        self.name = f"jaxtari-{game}"
        self.n_actions = int(env.action_space().n)
        self.max_episode_steps = max_episode_steps
        obs, self._state = self._reset(jax.random.PRNGKey(0))
        self.obs_dim = int(np.prod(obs.shape))
        self._t = 0

    def reset(self, seed: int) -> np.ndarray:
        obs, self._state = self._reset(self._jax.random.PRNGKey(seed))
        self._t = 0
        return np.asarray(obs, dtype=np.float32).ravel()

    def step(self, action: int):
        obs, self._state, r, term, trunc, _ = self._step(self._state, int(action))
        self._t += 1
        truncated = bool(trunc) or self._t >= self.max_episode_steps
        return np.asarray(obs, dtype=np.float32).ravel(), float(np.sign(r)), bool(term), truncated


# ---------------------------------------------------------------- simglucose (Typ-1-Diabetes)
class GlucoseEnv:
    """Virtuelle Patientin/virtueller Patient (UVA/Padova-Simulator), der Agent steuert nur die Basalrate.

    - Beobachtung: letzte `history` CGM-Werte (/400) und die Tageszeit (sin, cos)
    - Aktionen: Basalrate als Vielfaches der Grundrate der Person (BASAL_LEVELS)
    - Belohnung: 1 - Risikoindex/100 pro 3-Minuten-Schritt (1 = perfekt, 0 = sehr riskant)
    - Ende: Blutzucker < 70 oder > 350 mg/dl (Vorgabe von simglucose) oder nach `hours` Stunden

    Vereinfachung: Mahlzeiten kommen zufällig, es gibt keinen Mahlzeiten-Bolus.
    """

    BASAL_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)

    def __init__(self, patient: str = "adolescent#001", hours: int = 24, history: int = 12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from simglucose.actuator.pump import InsulinPump
            from simglucose.patient.t1dpatient import T1DPatient
            from simglucose.sensor.cgm import CGMSensor
            from simglucose.simulation.env import T1DSimEnv
            from simglucose.simulation.scenario_gen import RandomScenario
            from simglucose.controller.base import Action
        self._mods = (InsulinPump, T1DPatient, CGMSensor, T1DSimEnv, RandomScenario, Action)
        self.patient = patient
        self.history = history
        self.name = f"glucose-{patient.replace('#', '')}"
        self.obs_dim = history + 2
        self.n_actions = len(self.BASAL_LEVELS)
        self.max_episode_steps = hours * 20  # 3 Minuten pro Schritt
        p = T1DPatient.withName(patient)
        self.basal = float(p._params.u2ss * p._params.BW / 6000)  # U/min im Gleichgewicht
        self._env = None

    def _obs(self) -> np.ndarray:
        cgm = np.array(self._cgm[-self.history :], dtype=np.float32) / 400.0
        minutes = self._env.time.hour * 60 + self._env.time.minute
        angle = 2 * math.pi * minutes / 1440
        return np.concatenate([cgm, [math.sin(angle), math.cos(angle)]]).astype(np.float32)

    def reset(self, seed: int) -> np.ndarray:
        from datetime import datetime

        InsulinPump, T1DPatient, CGMSensor, T1DSimEnv, RandomScenario, _ = self._mods
        rng = np.random.default_rng(seed)
        start = datetime(2018, 1, 1, int(rng.integers(0, 24)), 0, 0)
        patient = T1DPatient.withName(self.patient, random_init_bg=True, seed=int(rng.integers(1 << 30)))
        sensor = CGMSensor.withName("Dexcom", seed=int(rng.integers(1 << 30)))
        scenario = RandomScenario(start_time=start, seed=int(rng.integers(1 << 30)))
        self._env = T1DSimEnv(patient, sensor, InsulinPump.withName("Insulet"), scenario)
        obs, _, _, _ = self._env.reset()
        self._cgm = [obs.CGM] * self.history
        self._t = 0
        return self._obs()

    def step(self, action: int):
        Action = self._mods[-1]
        basal = self.BASAL_LEVELS[int(action)] * self.basal
        obs, _, done, info = self._env.step(Action(basal=basal, bolus=0))
        self._cgm.append(obs.CGM)
        self._t += 1
        reward = 1.0 - min(float(info["risk"]), 100.0) / 100.0
        truncated = self._t >= self.max_episode_steps and not done
        return self._obs(), reward, bool(done), truncated


# ---------------------------------------------------------------- Register
@dataclass(frozen=True)
class EnvSpec:
    factory: Callable[[], Env]
    budgets: dict[str, int]  # Umgebungsschritte je Stufe
    agent: dict = field(default_factory=dict)  # empfohlene Agent-Einstellungen
    note: str = ""


ENVS: dict[str, EnvSpec] = {
    "deepsea10": EnvSpec(lambda: DeepSeaEnv(10), {"smoke": 300, "short": 10_000, "long": 30_000},
                         {"hidden": 64, "target_update_steps": 250}, "tiefe Exploration"),
    "deepsea15": EnvSpec(lambda: DeepSeaEnv(15), {"smoke": 300, "short": 15_000, "long": 60_000},
                         {"hidden": 64, "target_update_steps": 250}, "tiefe Exploration, schwer"),
    "deepsea20": EnvSpec(lambda: DeepSeaEnv(20), {"smoke": 300, "short": 20_000, "long": 100_000},
                         {"hidden": 64, "target_update_steps": 250}, "tiefe Exploration, sehr schwer"),
    "deepsea25": EnvSpec(lambda: DeepSeaEnv(25), {"smoke": 300, "short": 25_000, "long": 150_000},
                         {"hidden": 64, "target_update_steps": 250}, "tiefe Exploration, Skalierung (T12)"),
    "cartpole": EnvSpec(lambda: GymEnv("CartPole-v1"), {"smoke": 300, "short": 20_000, "long": 100_000},
                        {"hidden": 128}, "Grundfunktion"),
    "mountaincar": EnvSpec(lambda: GymEnv("MountainCar-v0"), {"smoke": 300, "short": 50_000, "long": 200_000},
                           {"hidden": 128}, "dünne Belohnung, Exploration"),
    "acrobot": EnvSpec(lambda: GymEnv("Acrobot-v1"), {"smoke": 300, "short": 30_000, "long": 100_000},
                       {"hidden": 128}, "dünne Belohnung"),
    "lunarlander": EnvSpec(lambda: GymEnv("LunarLander-v3"), {"smoke": 300, "short": 50_000, "long": 300_000},
                           {"hidden": 256, "layers": 2, "train_every": 4}, "Steuerung, dichte Belohnung"),
    "jaxtari-pong": EnvSpec(lambda: JaxtariEnv("pong"), {"smoke": 300, "short": 50_000, "long": 500_000},
                            {"hidden": 256, "layers": 2, "train_every": 4}, "Atari, objektbasiert"),
    "jaxtari-freeway": EnvSpec(lambda: JaxtariEnv("freeway"), {"smoke": 300, "short": 50_000, "long": 500_000},
                               {"hidden": 256, "layers": 2, "train_every": 4}, "Atari, dünne Belohnung"),
    "jaxtari-breakout": EnvSpec(lambda: JaxtariEnv("breakout"), {"smoke": 300, "short": 50_000, "long": 500_000},
                                {"hidden": 256, "layers": 2, "train_every": 4}, "Atari, objektbasiert"),
    "glucose-adolescent1": EnvSpec(lambda: GlucoseEnv("adolescent#001"),
                                   {"smoke": 300, "short": 20_000, "long": 100_000},
                                   {"hidden": 128, "gamma": 0.99}, "Medizin, Sicherheit"),
    "glucose-adult1": EnvSpec(lambda: GlucoseEnv("adult#001"), {"smoke": 300, "short": 20_000, "long": 100_000},
                              {"hidden": 128, "gamma": 0.99}, "Medizin, andere Person"),
}


# ---------------------------------------------------------------- Sicherheits-Regler für den Fallback
class _DiscreteLander:
    class unwrapped:  # noqa: N801  (gymnasium.heuristic fragt env.unwrapped.continuous)
        continuous = False


def lunar_heuristic(obs: np.ndarray) -> int:
    """Der fertige Regler aus Gymnasium für LunarLander (diskrete Aktionen)."""
    from gymnasium.envs.box2d.lunar_lander import heuristic

    return int(heuristic(_DiscreteLander, np.asarray(obs, dtype=np.float64)))


#: Name in ``AgentConfig.fallback_controller`` -> Regler (Beobachtung -> Aktion)
FALLBACKS = {"lunar_heuristic": lunar_heuristic}


def make_env(name: str) -> Env:
    if name not in ENVS:
        raise KeyError(f"Unbekannte Umgebung {name!r}. Verfügbar: {', '.join(ENVS)}")
    return ENVS[name].factory()
