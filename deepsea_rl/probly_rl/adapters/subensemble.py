"""probly subensemble: shared backbone, K heads. Also an example of how small a new adapter can be.

probly's ``subensemble`` keeps all layers but the last ``head_layer`` as one shared backbone and
copies the head K times. Note: probly freezes the backbone (it is meant for pretrained
networks). Learning from scratch, only the K heads are then trained on fixed random features.
With ``train_backbone=True`` the adapter takes the backbone out of probly's frozen wrapper so it
learns along with the heads (Bootstrapped DQN style: one torso, K heads).

With ``prior_scale > 0`` every member gets its own fixed random prior network on the input,
Q_k(s) = head_k(backbone(s)) + prior_scale * p_k(s), as in the ensemble adapter. The prior sees
the raw input, not the backbone features, so it stays fixed while the backbone learns.

Everything else (masks, own targets, loss) is reused from the ensemble adapter, because the
members come back as a ``ModuleList`` just like with ``ensemble``. The only addition: the
shared backbone is evaluated once per forward pass instead of once per member, otherwise a
subensemble would cost as much as a full ensemble.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from probly.method.ensemble import ensemble
from probly.method.subensemble import subensemble
from probly_rl.adapters.ensemble import EnsembleAdapter, NetFactory, QEnsemble, WithPrior, mlp

if TYPE_CHECKING:
    from probly_rl.config import AgentConfig


def _body(member: nn.Module) -> nn.Module:
    """The Sequential(backbone, head) of a member, with or without prior."""
    return member.net if isinstance(member, WithPrior) else member


class SharedBackboneQ(QEnsemble):
    """Members of the form Sequential(shared_backbone, head_k), optionally with a prior; the backbone runs once."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_obs) -> (K, B, A)."""
        h = _body(self.members[0])[0](x)
        out = []
        for m in self.members:
            if isinstance(m, WithPrior):
                with torch.no_grad():
                    p = m.prior(x)
                out.append(m.net[1](h) + m.scale * p)
            else:
                out.append(m[1](h))
        return torch.stack(out)


class DuelingLinear(nn.Module):
    """Dueling head of a subensemble member: Q = V(h) + A(h, a) - mean_a A(h, a) (Wang et al., 2016)."""

    def __init__(self, n_in: int, n_actions: int) -> None:
        """Value stream (n_in -> 1) and advantage stream (n_in -> n_actions) on the shared features."""
        super().__init__()
        self.value, self.advantage = nn.Linear(n_in, 1), nn.Linear(n_in, n_actions)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Q-values (B, A) from the shared features h (B, n_in)."""
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


def _unfreeze_backbone(members: nn.ModuleList) -> None:
    """Replace probly's frozen backbone wrapper by the plain backbone, shared by all members."""
    backbone = members[0][0].module  # probly wraps the backbone; the wrapper runs it under no_grad
    backbone.requires_grad_(True)
    backbone.train()
    for m in members:
        m[0] = backbone


def build_subensemble(
    obs_dim: int,
    n_actions: int,
    cfg: AgentConfig,
    net: NetFactory | None = None,
    num_members: int | None = None,
    prior_scale: float | None = None,
) -> EnsembleAdapter:
    """Builder for ``register_adapter``: probly subensemble with K heads of one linear layer each.

    ``cfg.train_backbone`` decides whether the shared backbone learns; ``prior_scale`` (default
    ``cfg.prior_scale``) adds a fixed random prior network per member.
    """
    if cfg.noisy:
        msg = "noisy networks are only supported by the ensemble adapter."
        raise ValueError(msg)
    if cfg.dueling and net is not None:
        msg = "dueling in the subensemble needs the default network; build the dueling heads into your own net."
        raise ValueError(msg)
    make = net if net is not None else (lambda: mlp(obs_dim, cfg.hidden, n_actions, cfg.layers))
    k = cfg.num_members if num_members is None else num_members
    prior = cfg.prior_scale if prior_scale is None else prior_scale
    members = subensemble(make(), num_heads=k, head_layer=1, reset_params=True)
    shared = all(isinstance(m, nn.Sequential) and len(m) == 2 and m[0] is members[0][0] for m in members)
    if cfg.dueling:  # every head becomes a value and an advantage stream on the shared features
        if not shared:
            msg = "dueling in the subensemble needs members of the form Sequential(backbone, head)."
            raise ValueError(msg)
        for m in members:
            n_in = [layer for layer in m[1].modules() if isinstance(layer, nn.Linear)][0].in_features
            m[1] = DuelingLinear(n_in, n_actions)
    if cfg.train_backbone:
        if not shared:
            msg = "train_backbone needs members of the form Sequential(backbone, head) with one shared backbone."
            raise ValueError(msg)
        _unfreeze_backbone(members)
    if prior > 0:
        priors = ensemble(make(), num_members=k, reset_params=True)  # every prior gets its own weights
        priors.requires_grad_(False)
        members = nn.ModuleList(WithPrior(m, p, prior) for m, p in zip(members, priors, strict=True))
    q = SharedBackboneQ.from_members(members) if shared else QEnsemble.from_members(members)
    return EnsembleAdapter(q, cfg.mask_prob)
