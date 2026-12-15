"""Baut Umgebung, Unsicherheitsmodell und Agent aus einer Konfiguration."""

from __future__ import annotations

import copy
import functools

import numpy as np
import torch
import yaml
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .ensemble_dqn import EnsembleDQN
from .env import GlucoseEnv
from .uncertainty import UncertaintyConfig, UncertaintyEstimator
from .wrappers import InfluenceConfig, UncertaintyWrapper

ALGOS = {"SAC": SAC, "PPO": PPO, "DQN": DQN, "ENSDQN": EnsembleDQN}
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


def align_discrete_ppo_start(model, env_cfg: dict) -> None:
    """PPO diskret: Startverteilung der Stufen wie in ``env.start_distribution``.

    SB3 initialisiert den Ausgabekopf der Policy mit sehr kleinen Gewichten (Faktor 0.01), die
    Start-Logits sind also praktisch die Bias-Werte. Setzt man den Bias auf log(Wahrscheinlichkeit),
    verhält sich die Policy am Anfang wie die kontinuierliche Variante (auf Stufen gerundet).
    Danach lernt sie ganz normal weiter.
    """
    if env_cfg.get("start_distribution") is None or env_cfg.get("action_type") != "discrete":
        return
    if env_cfg.get("discrete_layout", "multi") != "multi":
        return
    env = GlucoseEnv(**env_cfg)
    basal_p, bolus_p = env.start_level_probs()
    logits = np.log(np.concatenate([basal_p, bolus_p] if env.learn_bolus else [basal_p]))
    with torch.no_grad():
        bias = model.policy.action_net.bias
        bias.copy_(torch.as_tensor(logits, dtype=bias.dtype, device=bias.device))


def get_algo(cfg: dict):
    """Algorithmus-Klasse holen und prüfen, ob er zum Aktionsraum passt."""
    name = cfg["agent"]["algo"].upper()
    if name not in ALGOS:
        raise SystemExit(f"Unbekannter Algorithmus {name!r} (vorhanden: {', '.join(ALGOS)})")
    action_type = cfg["env"].get("action_type", "continuous")
    layout = cfg["env"].get("discrete_layout", "multi")
    if name == "SAC" and action_type != "continuous":
        raise SystemExit("SAC braucht env.action_type=continuous.")
    if name in ("DQN", "ENSDQN") and (action_type != "discrete" or (layout != "flat" and cfg["env"].get("learn_bolus", True))):
        raise SystemExit(f"{name} braucht env.action_type=discrete und env.discrete_layout=flat.")
    return ALGOS[name]


def glucose_env_class(cfg: dict, default=GlucoseEnv):
    """Umgebungsklasse laut ``cfg["simulator"]``: simglucose (Standard, auch wenn der Eintrag fehlt) oder eth.

    ``default`` ist die simglucose-Klasse; eval_shift.py tauscht sie gegen ``ShiftedGlucoseEnv`` aus.
    Das ETH-Modell wird nur importiert, wenn es gewählt ist. Seine Einstellungen stehen im Abschnitt ``eth``.
    """
    simulator = cfg.get("simulator", "simglucose")
    if simulator == "simglucose":
        return default
    if simulator == "eth":
        from .eth import ETHGlucoseEnv

        return functools.partial(ETHGlucoseEnv, **(cfg.get("eth") or {}))
    raise SystemExit(f"Unbekannter simulator {simulator!r} (vorhanden: simglucose, eth)")


def build_estimator(cfg: dict, obs_dim: int) -> UncertaintyEstimator:
    unc = {k: v for k, v in cfg["uncertainty"].items() if k not in _UNC_TRAINING_KEYS}
    unc.setdefault("device", resolve_device(cfg.get("device", "auto")))
    return UncertaintyEstimator(obs_dim=obs_dim, act_dim=1, cfg=UncertaintyConfig(**unc), seed=cfg.get("seed", 0))


def make_env(cfg: dict, estimator: UncertaintyEstimator, seed: int, train_mode: bool = True, monitor_dir: str | None = None):
    env_kwargs = copy.deepcopy(cfg["env"])
    env = glucose_env_class(cfg)(**env_kwargs, seed=seed)
    env = UncertaintyWrapper(env, estimator, InfluenceConfig(**cfg["influence"]), train_mode=train_mode)
    if monitor_dir is not None:
        env = Monitor(env, monitor_dir, info_keywords=())
    return env


def build_training(cfg: dict, run_dir: str):
    probe = glucose_env_class(cfg)(**cfg["env"])
    estimator = build_estimator(cfg, probe.observation_space.shape[0])
    seed = cfg.get("seed", 0)
    n_envs = cfg.get("n_envs", 1)
    vec_env = DummyVecEnv(
        [lambda i=i: make_env(cfg, estimator, seed + i, monitor_dir=f"{run_dir}/monitor_{i}") for i in range(n_envs)]
    )
    algo = get_algo(cfg)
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
    if algo is PPO:
        align_discrete_ppo_start(model, cfg["env"])
    return model, vec_env, estimator
