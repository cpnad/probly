"""Ensemble of Q-networks from probly, optionally with randomized prior functions.

probly builds the K differently initialized networks (``ensemble``) and decomposes the
variance of their predictions (``SecondOrderVarianceDecomposition``). The forward pass is
done here and packed directly into a probly ``TorchSample``. That gives bit-identical values
to ``representer(...).predict()`` but is about 8x faster.

With ``prior_scale > 0`` every member gets a fixed random prior network (Osband et al., 2018):
Q_k(s) = f_k(s) + prior_scale * p_k(s), where p_k is never trained.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from probly.method.ensemble import ensemble
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representation.sample.torch import TorchSample
from probly_rl.adapters.base import UncertaintyAdapter

if TYPE_CHECKING:
    from probly_rl.adapters.base import Batch
    from probly_rl.config import AgentConfig

NetFactory = Callable[[], nn.Module]


def mlp(n_in: int, hidden: int, n_out: int, layers: int = 1) -> nn.Sequential:
    """Default Q-network: ``layers`` hidden ReLU layers of width ``hidden``."""
    mods: list[nn.Module] = []
    size = n_in
    for _ in range(layers):
        mods += [nn.Linear(size, hidden), nn.ReLU()]
        size = hidden
    mods.append(nn.Linear(size, n_out))
    return nn.Sequential(*mods)


class WithPrior(nn.Module):
    """Trainable network plus a fixed prior network."""

    def __init__(self, net: nn.Module, prior: nn.Module, scale: float) -> None:
        """Q(s) = net(s) + scale * prior(s); the prior is never trained."""
        super().__init__()
        self.net = net
        self.prior = prior
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Q-values (B, A)."""
        with torch.no_grad():
            p = self.prior(x)
        return self.net(x) + self.scale * p


def sigma_of(s: TorchSample) -> torch.Tensor:
    """Sigma (B, A) of a probly sample of point predictions.

    probly splits the variance into aleatoric + epistemic. The members output point values,
    so aleatoric = 0 and epistemic = variance over the K members.
    """
    return SecondOrderVarianceDecomposition(s).epistemic.sqrt()


class QEnsemble:
    """K Q-networks. Output (K, B, A); uncertainty via probly."""

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        num_members: int,
        hidden: int = 128,
        prior_scale: float = 0.0,
        layers: int = 1,
        net: NetFactory | None = None,
    ) -> None:
        """Build K members with probly ``ensemble``; ``net`` returns a fresh base network per call."""
        make = net if net is not None else (lambda: mlp(n_obs, hidden, n_actions, layers))
        base: nn.Module = make()
        if prior_scale > 0:
            base = WithPrior(base, make(), prior_scale)
        if num_members == 1:
            self.members = nn.ModuleList([base])
        else:
            # reset_params=True: every member (and every prior) gets its own initial weights
            self.members = ensemble(base, num_members=num_members, reset_params=True)
        for name, p in self.members.named_parameters():
            if ".prior." in f".{name}":
                p.requires_grad_(False)

    @classmethod
    def from_members(cls, members: nn.ModuleList) -> QEnsemble:
        """Wrap ready members, e.g. from another probly method that returns a ModuleList."""
        q = cls.__new__(cls)
        q.members = members
        return q

    @property
    def k(self) -> int:
        """Number of members."""
        return len(self.members)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_obs) -> (K, B, A)."""
        return torch.stack([m(x) for m in self.members])

    def sample(self, x: torch.Tensor) -> TorchSample:
        """Predictions as a probly sample, tensor (B, A, K)."""
        return TorchSample(self(x).movedim(0, -1), sample_dim=-1)

    def mean_and_sigma(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean Q and sigma, both (B, A)."""
        s = self.sample(x)
        return s.tensor.mean(dim=s.sample_axis), sigma_of(s)

    def parameters(self) -> list[nn.Parameter]:
        """Trainable parameters (prior networks and frozen parts excluded)."""
        return [p for p in self.members.parameters() if p.requires_grad]

    def copy(self) -> QEnsemble:
        """Deep copy of the members, keeping shared submodules shared."""
        new = copy.copy(self)
        new.members = copy.deepcopy(self.members)
        return new

    def load_from(self, other: QEnsemble) -> None:
        """Copy all weights from ``other``."""
        self.members.load_state_dict(other.members.state_dict())


def backup_weight(q_next: torch.Tensor, temperature: float) -> torch.Tensor:
    """SUNRISE (Lee et al., 2021): learn targets the ensemble disagrees on less strongly.

    q_next: (K, B). Returns weights (B,) in (0.5, 1.0]; all ones for temperature 0.
    """
    if temperature <= 0 or q_next.shape[0] < 2:
        return torch.ones(q_next.shape[1], device=q_next.device)
    sigma = q_next.std(0, unbiased=False)
    return torch.sigmoid(-sigma * temperature) + 0.5


class EnsembleAdapter(UncertaintyAdapter):
    """probly ensemble with bootstrap masks and one target per member (Bootstrapped DQN style).

    With ``num_members=1`` this is plain DQN.
    """

    supports_target_bonus = True

    def __init__(self, q: QEnsemble, mask_prob: float = 0.5) -> None:
        """Wrap a :class:`QEnsemble`; each member learns a transition with probability ``mask_prob``."""
        self.q = q
        self.mask_prob = mask_prob

    @classmethod
    def build(
        cls,
        obs_dim: int,
        n_actions: int,
        cfg: AgentConfig,
        net: NetFactory | None = None,
        num_members: int | None = None,
        prior_scale: float | None = None,
    ) -> EnsembleAdapter:
        """Builder for the adapter registry; ``None`` means: take the value from ``cfg``."""
        k = cfg.num_members if num_members is None else num_members
        prior = cfg.prior_scale if prior_scale is None else prior_scale
        q = QEnsemble(obs_dim, n_actions, k, cfg.hidden, prior_scale=prior, layers=cfg.layers, net=net)
        return cls(q, cfg.mask_prob)

    @property
    def num_members(self) -> int:  # type: ignore[override]
        """K members."""
        return self.q.k

    @property
    def mask_dim(self) -> int:
        """One mask entry per member."""
        return self.q.k

    def make_mask(self, rng: np.random.Generator) -> np.ndarray:
        """Bernoulli(mask_prob) per member, at least one member learns every transition."""
        k = self.q.k
        if k == 1:
            return np.ones(1, np.float32)
        mask = (rng.random(k) < self.mask_prob).astype(np.float32)
        if not mask.any():
            mask[rng.integers(k)] = 1.0
        return mask

    def parameters(self) -> list[nn.Parameter]:
        """Trainable parameters of all members."""
        return self.q.parameters()

    def sample(self, x: torch.Tensor) -> TorchSample:
        """Q-values of all members as a probly sample (B, A, K)."""
        return self.q.sample(x)

    def greedy_action(self, x: torch.Tensor) -> int:
        """Argmax of the mean over the members."""
        return int(self.q(x)[:, 0].mean(0).argmax())

    def loss(self, batch: Batch, target: EnsembleAdapter, cfg: AgentConfig, bonus: float = 0.0) -> torch.Tensor:
        """Masked Huber loss, one (double) DQN target per member.

        With ``bonus`` > 0 the target becomes optimistic: r + min(bonus * sigma(s, a), clip) + discount * Q(s').
        sigma is the disagreement of the target members on the action taken. Because the bonus is part
        of what is learned, it travels back over the Bellman updates: the agent learns how much unknown
        territory an action opens up in the future, not only in the next step.
        """
        s, a, r, s2, done, mask, disc = batch
        k = self.q.k
        idx = a.view(1, -1, 1).expand(k, -1, 1)
        q = self.q(s).gather(2, idx).squeeze(2)  # (K, B)
        with torch.no_grad():
            q_next_target = target.q(s2)  # (K, B, A)
            if cfg.double_dqn:
                best = self.q(s2).argmax(dim=2, keepdim=True)  # every member chooses itself
                q_next = q_next_target.gather(2, best).squeeze(2)
            else:
                q_next = q_next_target.max(dim=2).values
            if bonus > 0:
                sigma = target.q(s).gather(2, idx).squeeze(2).std(0, unbiased=False)  # (B,)
                r = r + (bonus * sigma).clamp(max=cfg.target_bonus_clip)
            # own target per member; the one-step form keeps earlier results bit-identical
            y = r + cfg.gamma * (1 - done) * q_next if cfg.n_step == 1 else r + disc * (1 - done) * q_next
            weight = backup_weight(q_next, cfg.weighted_backup)  # (B,)
        return (mask * weight * F.smooth_l1_loss(q, y, reduction="none")).sum() / mask.sum().clamp(min=1)

    def copy(self) -> EnsembleAdapter:
        """Independent copy, used as target network."""
        return EnsembleAdapter(self.q.copy(), self.mask_prob)

    def state_dict(self) -> dict[str, Any]:
        """Weights of all members (including priors)."""
        return self.q.members.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load weights from :meth:`state_dict`."""
        self.q.members.load_state_dict(state)

    def to(self, device: torch.device | str) -> EnsembleAdapter:
        """Move all members to ``device``."""
        self.q.members.to(device)
        return self
