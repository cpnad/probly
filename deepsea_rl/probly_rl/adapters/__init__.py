"""Adapters between the agent and probly uncertainty methods, plus a small name registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from probly_rl.adapters.base import UncertaintyAdapter
from probly_rl.adapters.dropout import DropoutAdapter
from probly_rl.adapters.ensemble import EnsembleAdapter, QEnsemble, WithPrior, backup_weight, mlp, sigma_of
from probly_rl.adapters.subensemble import SharedBackboneQ, build_subensemble

if TYPE_CHECKING:
    from collections.abc import Callable

#: Maps a name to a builder ``(obs_dim, n_actions, cfg, net, num_members, prior_scale) -> adapter``.
ADAPTERS: dict[str, Callable[..., UncertaintyAdapter]] = {
    "ensemble": EnsembleAdapter.build,
    "dropout": DropoutAdapter.build,
    "subensemble": build_subensemble,
}


def register_adapter(name: str, builder: Callable[..., UncertaintyAdapter]) -> None:
    """Make a custom adapter available as ``UncertaintyDQN(..., uncertainty=name)``."""
    ADAPTERS[name] = builder


__all__ = [
    "ADAPTERS",
    "DropoutAdapter",
    "EnsembleAdapter",
    "QEnsemble",
    "SharedBackboneQ",
    "UncertaintyAdapter",
    "WithPrior",
    "backup_weight",
    "build_subensemble",
    "mlp",
    "register_adapter",
    "sigma_of",
]
