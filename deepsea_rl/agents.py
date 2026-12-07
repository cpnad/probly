"""Varianten für die Experimente dieses Projekts, gebaut aus dem Blueprint `probly_rl`.

Varianten (alle mit gleichem Budget an Umgebungsschritten):

    dqn               ein Q-Netz, epsilon-greedy (Referenz)
    ens_eps           Ensemble, epsilon-greedy auf Q̄
    ens_ucb           Ensemble, UCB: argmax(Q̄ + beta·sigma) von Anfang an
    ens_switch        Ensemble, epsilon-greedy bis switch_frac des Budgets, danach UCB  (unser Verfahren)
    ens_switch_prior  wie ens_switch, plus Randomized Prior Functions
    ens_ucb_prior     UCB von Anfang an, plus Prior (Prior macht sigma schon am Start sinnvoll)
    boot              Bootstrapped DQN: pro Episode ein zufälliges Mitglied, ihm folgen (Thompson)
    boot_prior        Bootstrapped DQN + Prior (Osband et al. 2018), starke Vergleichsbasis
    drop_ucb          MC-Dropout aus probly statt Ensemble, UCB von Anfang an
    drop_switch       MC-Dropout, epsilon-greedy, dann UCB
    ens_eps_prior     Ensemble + Prior, epsilon-greedy auf Q̄ (ohne UCB, z. B. für den Bonus im Target)
    sub_switch_prior  wie ens_switch_prior, aber Subensemble: ein mitlernender Rumpf, K Köpfe, Prior je Kopf
    ens_rainbow       ens_switch_prior + Dueling, Prioritized Replay (nur TD-Fehler, ohne σ), Thompson + UCB
                      nach der ε-Phase und εz-greedy (μ = 2); Standard der Testreihe (03.12., T36, T41 bis T43)

Der Agent selbst steckt in `probly_rl.UncertaintyDQN`. Hier wird nur festgelegt, welche
Unsicherheitsquelle, welche Explorationsregel und ob Prior-Netze.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from envs import ENVS, FALLBACKS, make_env
from probly_rl import STANDARD_SETTINGS, AgentConfig, RunResult, UncertaintyDQN
from probly_rl.adapters import backup_weight
from probly_rl.replay import ReplayBuffer

__all__ = ["VARIANTS", "AgentConfig", "ReplayBuffer", "RunResult", "backup_weight", "make_config", "run"]

VARIANTS: dict[str, dict] = {
    "dqn": {"k": 1, "explore": "eps", "prior": False},
    "ens_eps": {"explore": "eps", "prior": False},
    "ens_ucb": {"explore": "ucb", "prior": False},
    "ens_switch": {"explore": "switch", "prior": False},
    "ens_switch_prior": {"explore": "switch", "prior": True},
    "ens_ucb_prior": {"explore": "ucb", "prior": True},
    "boot": {"explore": "thompson", "prior": False},
    "boot_prior": {"explore": "thompson", "prior": True},
    "drop_ucb": {"uncertainty": "dropout", "explore": "ucb", "prior": False},
    "drop_switch": {"uncertainty": "dropout", "explore": "switch", "prior": False},
    "ens_eps_prior": {"explore": "eps", "prior": True},
    "sub_switch_prior": {"uncertainty": "subensemble", "explore": "switch", "prior": True, "cfg": {"train_backbone": True}},
    "ens_rainbow": {"explore": "switch", "prior": True, "cfg": dict(STANDARD_SETTINGS)},  # = AgentConfig.standard()
}


def make_config(env_name: str, total_steps: int | None = None, budget: str = "short", **overrides) -> AgentConfig:
    """Standardwerte + Empfehlungen der Umgebung + eigene Änderungen."""
    spec = ENVS[env_name]
    values = {**spec.agent, **overrides}
    values["total_steps"] = total_steps if total_steps is not None else spec.budgets[budget]
    return AgentConfig(**values)


def run(env_name: str, variant: str, seed: int, cfg: AgentConfig) -> RunResult:
    if variant not in VARIANTS:
        raise ValueError(f"Unbekannte Variante {variant!r}. Erlaubt: {', '.join(VARIANTS)}")
    v = VARIANTS[variant]
    cfg = replace(cfg, **v.get("cfg", {}))  # feste Einstellungen der Variante
    torch.set_num_threads(1)
    agent = UncertaintyDQN(
        make_env(env_name),
        eval_env=make_env(env_name),
        uncertainty=v.get("uncertainty", "ensemble"),
        explore=v["explore"],
        config=cfg,
        seed=seed,
        num_members=v.get("k"),  # None: Ensemble nimmt cfg.num_members, Dropout cfg.mc_samples
        prior_scale=cfg.prior_scale if v["prior"] else 0.0,
        name=variant,
        fallback=FALLBACKS[cfg.fallback_controller] if cfg.fallback_controller else None,
    )
    result = agent.learn()
    result.env = env_name  # Registername (z. B. "cartpole"), nicht der Gymnasium-Name
    return result
