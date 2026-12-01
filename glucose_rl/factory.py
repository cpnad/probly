"""Baut Umgebung, Unsicherheitsmodell und Agent aus einer Konfiguration."""

from __future__ import annotations

import copy

import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .env import GlucoseEnv
from .uncertainty import UncertaintyConfig, UncertaintyEstimator
from .wrappers import InfluenceConfig, UncertaintyWrapper

ALGOS = {"SAC": SAC, "PPO": PPO}
_UNC_TRAINING_KEYS = ("train_freq", "gradient_steps")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_device(name: str | None = "auto") -> str:
    """'auto' -> mps (Apple-GPU) > cuda > cpu; sonst den angegebenen Namen."""
    name = name or "auto"
    if name != "auto":
        if name == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("device=mps angefordert, aber MPS ist nicht verfügbar.")
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_estimator(cfg: dict, obs_dim: int) -> UncertaintyEstimator:
    unc = {k: v for k, v in cfg["uncertainty"].items() if k not in _UNC_TRAINING_KEYS}
    unc.setdefault("device", resolve_device(cfg.get("device", "auto")))
    return UncertaintyEstimator(obs_dim=obs_dim, act_dim=1, cfg=UncertaintyConfig(**unc), seed=cfg.get("seed", 0))


def make_env(cfg: dict, estimator: UncertaintyEstimator, seed: int, train_mode: bool = True, monitor_dir: str | None = None):
    env_kwargs = copy.deepcopy(cfg["env"])
    env = GlucoseEnv(**env_kwargs, seed=seed)
    env = UncertaintyWrapper(env, estimator, InfluenceConfig(**cfg["influence"]), train_mode=train_mode)
    if monitor_dir is not None:
        env = Monitor(env, monitor_dir, info_keywords=())
    return env


def build_training(cfg: dict, run_dir: str):
    probe = GlucoseEnv(**cfg["env"])
    estimator = build_estimator(cfg, probe.observation_space.shape[0])
    seed = cfg.get("seed", 0)
    n_envs = cfg.get("n_envs", 1)
    vec_env = DummyVecEnv(
        [lambda i=i: make_env(cfg, estimator, seed + i, monitor_dir=f"{run_dir}/monitor_{i}") for i in range(n_envs)]
    )
    algo = ALGOS[cfg["agent"]["algo"].upper()]
    model = algo(
        "MlpPolicy",
        vec_env,
        policy_kwargs=cfg["agent"].get("policy_kwargs"),
        seed=seed,
        verbose=0,
        tensorboard_log=f"{run_dir}/tb",
        device=resolve_device(cfg.get("device", "auto")),
        **cfg["agent"].get("hyperparams", {}),
    )
    return model, vec_env, estimator
