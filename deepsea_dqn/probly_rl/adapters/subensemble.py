"""probly subensemble: shared backbone, K heads. Also an example of how small a new adapter can be.

probly's ``subensemble`` keeps all layers but the last ``head_layer`` as one shared backbone and
copies the head K times. Note: probly freezes the backbone (it is meant for pretrained
networks). Learning from scratch, only the K heads are trained on fixed random features.
Everything else (masks, own targets, loss) is reused from the ensemble adapter, because the
members come back as a ``ModuleList`` just like with ``ensemble``. The only addition: the
shared backbone is evaluated once per forward pass instead of once per member, otherwise a
subensemble would cost as much as a full ensemble.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from probly.method.subensemble import subensemble
from probly_rl.adapters.ensemble import EnsembleAdapter, NetFactory, QEnsemble, mlp

if TYPE_CHECKING:
    from probly_rl.config import AgentConfig


class SharedBackboneQ(QEnsemble):
    """Members of the form Sequential(shared_backbone, head_k); the backbone runs once."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_obs) -> (K, B, A)."""
        h = self.members[0][0](x)
        return torch.stack([m[1](h) for m in self.members])


def build_subensemble(
    obs_dim: int,
    n_actions: int,
    cfg: AgentConfig,
    net: NetFactory | None = None,
    num_members: int | None = None,
    prior_scale: float | None = None,
) -> EnsembleAdapter:
    """Builder for ``register_adapter``: probly subensemble with K heads of one linear layer each."""
    if prior_scale:
        msg = "Prior networks are not supported by the subensemble adapter; pass prior_scale=0."
        raise ValueError(msg)
    base = net() if net is not None else mlp(obs_dim, cfg.hidden, n_actions, cfg.layers)
    k = cfg.num_members if num_members is None else num_members
    members = subensemble(base, num_heads=k, head_layer=1, reset_params=True)
    shared = all(isinstance(m, nn.Sequential) and len(m) == 2 and m[0] is members[0][0] for m in members)
    q = SharedBackboneQ.from_members(members) if shared else QEnsemble.from_members(members)
    return EnsembleAdapter(q, cfg.mask_prob)
