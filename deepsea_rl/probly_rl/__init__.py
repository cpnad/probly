"""probly_rl: a blueprint for DQN agents that explore with probly uncertainty.

Plug in an environment, optionally a network, pick a probly method and an exploration rule::

    from probly_rl import UncertaintyDQN
    agent = UncertaintyDQN(env, uncertainty="ensemble", explore="switch")
    agent.learn()

New probly methods are added as adapters (see :class:`probly_rl.adapters.UncertaintyAdapter`)
and registered with :func:`probly_rl.adapters.register_adapter`.
"""

from probly_rl.adapters import (
    ADAPTERS,
    DropoutAdapter,
    EnsembleAdapter,
    UncertaintyAdapter,
    register_adapter,
)
from probly_rl.agent import EXPLORE_MODES, UncertaintyDQN
from probly_rl.config import AgentConfig, RunResult
from probly_rl.env import Env, GymnasiumEnv, as_env

__all__ = [
    "ADAPTERS",
    "EXPLORE_MODES",
    "AgentConfig",
    "DropoutAdapter",
    "EnsembleAdapter",
    "Env",
    "GymnasiumEnv",
    "RunResult",
    "UncertaintyAdapter",
    "UncertaintyDQN",
    "as_env",
    "register_adapter",
]
