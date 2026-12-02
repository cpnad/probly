"""MC dropout from probly: one network, uncertainty from K stochastic forward passes.

probly's ``dropout`` transformation puts a dropout layer in front of every linear layer
except the first (Gal and Ghahramani, 2016). The network is trained like a normal DQN
network with dropout active. For a sample, the batch is repeated K = ``mc_samples`` times and
passed through the network in training mode, so every copy gets its own dropout mask. Targets
and the greedy evaluation action use the network without dropout.

Two known limits, relevant when comparing with ensembles:

- MC-dropout variance hardly shrinks with more data, because it is tied to the fixed dropout
  rate rather than to how much the model has seen (Osband et al., 2016 and 2018). UCB on it is
  therefore expected to explore less purposefully than with an ensemble.
- The K samples are fresh on every call, so there is no fixed "member" to follow for a whole
  episode. Thompson sampling is refused for this adapter (``consistent_members = False``).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
import torch.nn.functional as F

from probly.representation.sample.torch import TorchSample
from probly.transformation import dropout
from probly_rl.adapters.base import UncertaintyAdapter
from probly_rl.adapters.ensemble import NetFactory, mlp

if TYPE_CHECKING:
    from probly_rl.adapters.base import Batch
    from probly_rl.config import AgentConfig


class DropoutAdapter(UncertaintyAdapter):
    """probly MC dropout as the uncertainty source of a DQN agent."""

    consistent_members = False

    def __init__(self, model: nn.Module, num_samples: int) -> None:
        """Wrap a network that already contains dropout layers; ``num_samples`` MC passes per sample."""
        if not any(isinstance(m, nn.Dropout) for m in model.modules()):
            msg = "The model has no dropout layer. probly adds them before every linear layer except the first."
            raise ValueError(msg)
        if num_samples < 2:
            msg = f"MC dropout needs at least 2 samples for a variance, got {num_samples}."
            raise ValueError(msg)
        self.model = model
        self.num_members = num_samples

    @classmethod
    def build(
        cls,
        obs_dim: int,
        n_actions: int,
        cfg: AgentConfig,
        net: NetFactory | None = None,
        num_members: int | None = None,
        prior_scale: float | None = None,
    ) -> DropoutAdapter:
        """Builder for the adapter registry; ``num_members`` overrides ``cfg.mc_samples``."""
        if prior_scale:
            msg = "Prior networks are only supported by the ensemble adapter; pass prior_scale=0."
            raise ValueError(msg)
        if cfg.dueling or cfg.noisy:
            msg = "dueling and noisy networks are only supported by the ensemble adapter."
            raise ValueError(msg)
        base = net() if net is not None else mlp(obs_dim, cfg.hidden, n_actions, cfg.layers)
        k = cfg.mc_samples if num_members is None else num_members
        return cls(dropout(base, p=cfg.dropout_p), k)

    def parameters(self) -> list[nn.Parameter]:
        """All network parameters."""
        return list(self.model.parameters())

    def sample(self, x: torch.Tensor) -> TorchSample:
        """K stochastic forward passes as a probly sample (B, A, K)."""
        self.model.train()  # dropout active
        b = x.shape[0]
        out = self.model(x.repeat(self.num_members, 1))  # (K*B, A), one dropout mask per row
        return TorchSample(out.view(self.num_members, b, -1).movedim(0, -1), sample_dim=-1)

    def greedy_action(self, x: torch.Tensor) -> int:
        """Argmax of the network without dropout."""
        self.model.eval()
        return int(self.model(x)[0].argmax())

    def loss(self, batch: Batch, target: DropoutAdapter, cfg: AgentConfig, bonus: float = 0.0) -> torch.Tensor:  # noqa: ARG002
        """Huber loss with dropout in the online network; targets without dropout. No target bonus."""
        s, a, r, s2, done, _, disc = batch
        self.model.train()
        q = self.model(s).gather(1, a.view(-1, 1)).squeeze(1)  # (B,)
        with torch.no_grad():
            self.model.eval()
            target.model.eval()
            q_next_target = target.model(s2)  # (B, A)
            if cfg.double_dqn:
                q_next = q_next_target.gather(1, self.model(s2).argmax(1, keepdim=True)).squeeze(1)
            else:
                q_next = q_next_target.max(dim=1).values
            y = r + cfg.gamma * (1 - done) * q_next if cfg.n_step == 1 else r + disc * (1 - done) * q_next
        self.model.train()
        return F.smooth_l1_loss(q, y)

    def copy(self) -> DropoutAdapter:
        """Independent copy, used as target network."""
        return DropoutAdapter(copy.deepcopy(self.model), self.num_members)

    def state_dict(self) -> dict[str, Any]:
        """Network weights."""
        return self.model.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load weights from :meth:`state_dict`."""
        self.model.load_state_dict(state)

    def to(self, device: torch.device | str) -> DropoutAdapter:
        """Move the network to ``device``."""
        self.model.to(device)
        return self
