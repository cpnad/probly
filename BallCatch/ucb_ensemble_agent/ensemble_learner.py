"""Ensemble DQN update: per-member Huber TD loss against each member's own target network."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ucb_ensemble_agent.probly_uncertainty import member_q_values


@dataclass(frozen=True)
class LearnerConfig:
    """Step 3 settings ("ballcatch_original"); nothing tuned."""

    gamma: float = 0.985
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 600  # transitions before the first gradient update
    target_sync_updates: int = 450  # hard target copy every 450 GRADIENT UPDATES


class EnsembleDQN:
    """K online members, K target members, one Adam over all trainable member parameters.

    Member k is trained only against target member k (vanilla DQN target, no double DQN). All members
    see the same batch. No gradient clipping. The target is synced after every 450th update.
    """

    def __init__(
        self, members: nn.ModuleList, config: LearnerConfig | None = None
    ) -> None:
        self.cfg = config or LearnerConfig()
        self.members = members
        self.target = copy.deepcopy(members).requires_grad_(False)
        self.trainable = [p for p in members.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.trainable, lr=self.cfg.lr)
        self.updates = 0
        self.target_syncs = 0

    @property
    def num_members(self) -> int:
        return len(self.members)

    def td_targets(
        self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor
    ) -> torch.Tensor:
        """y[k, b] = r[b] + gamma * (1 - terminated[b]) * max_a' Q_target_k(s'[b], a'); shape (K, B)."""
        with torch.no_grad():
            q_next = member_q_values(self.target, next_obs).max(dim=2).values  # (K, B)
            return rewards + self.cfg.gamma * (1.0 - terminated) * q_next

    def loss(self, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Mean over members and batch of the Huber loss between Q_k(s, a) and member k's own target."""
        obs, actions, rewards, next_obs, terminated = batch
        q_all = member_q_values(self.members, obs)  # (K, B, A)
        index = actions.view(1, -1, 1).expand(self.num_members, -1, 1)
        q_taken = q_all.gather(2, index).squeeze(2)  # (K, B)
        y = self.td_targets(rewards, next_obs, terminated)
        return F.smooth_l1_loss(q_taken, y)

    def update(self, batch: tuple[torch.Tensor, ...]) -> float:
        """One gradient step; syncs the target after every ``target_sync_updates``-th update."""
        loss = self.loss(batch)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.cfg.target_sync_updates == 0:
            self.sync_target()
        return float(loss.detach())

    def sync_target(self) -> None:
        """Hard copy of all online weights (priors included; they are equal anyway) into the target."""
        self.target.load_state_dict(self.members.state_dict())
        self.target_syncs += 1
