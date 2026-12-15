"""Ensemble-DQN nach der Idee aus probly (cpnad/probly, experiments/rl_uncertainty).

Im probly-Fork werden K DQN-Agenten unabhängig trainiert; die Uneinigkeit ihrer Q-Werte
ist die (epistemische) Unsicherheit. Zur Testzeit wird vorsichtig gehandelt mit
Lower Confidence Bound:  a = argmax( Q_mittel - beta * Q_std ).

Hier ist das auf Stable-Baselines3 aufgebaut (damit Logging, TensorBoard, Checkpoints und
evaluate.py wie bei PPO/SAC/DQN funktionieren):
  - Ein Q-Netz mit K unabhängigen Köpfen (eigene MLPs, eigene Initialisierung).
  - Jeder Kopf hat sein eigenes Target und lernt nur auf einer zufälligen Teilmenge jedes
    Minibatches (Bootstrap-Maske, ``bootstrap_p``). So bleiben die Köpfe verschieden,
    obwohl sie sich einen Replay-Buffer teilen - Ersatz für die getrennten Agenten im Fork.
  - Aktionswahl: argmax(mean - act_beta * std). Im Training act_beta=0 (wie im Fork),
    evaluate.py setzt ``agent.eval_lcb_beta``.
  - Unsicherheit wie im Fork: softmax(Q) pro Kopf -> probly-Entropie-Zerlegung
    (aleatorisch / epistemisch / total). Wird geloggt als ``ensemble_q/...``.

Diese Q-Unsicherheit ist unabhängig vom Dynamik-Ensemble in ``uncertainty.py``
(Fallback + Bonus), das alle Agenten zusätzlich nutzen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from probly.quantification import quantify
from probly.representation.distribution.torch_categorical import (
    TorchCategoricalDistributionSample,
    TorchProbabilityCategoricalDistribution,
)
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn


def q_ensemble_uncertainty(q_all: th.Tensor) -> dict[str, th.Tensor]:
    """Unsicherheit aus Q-Werten der Köpfe, Form (K, batch, n_actions) -> je (batch,).

    Wie im probly-Fork: softmax(Q) je Kopf als kategoriale Verteilung, dann probly-Zerlegung.
    Zusätzlich die direkt interpretierbare Streuung der Q-Werte der gewählten (besten) Aktion.
    """
    probs = th.softmax(q_all.float().cpu(), dim=-1)
    sample = TorchCategoricalDistributionSample(tensor=TorchProbabilityCategoricalDistribution(probs), sample_dim=0)
    dec = quantify(sample)
    mean = q_all.mean(0)
    best = mean.argmax(-1, keepdim=True)
    q_std = q_all.std(0, unbiased=False).gather(-1, best).squeeze(-1)
    return {
        "epistemic": th.as_tensor(dec.epistemic),
        "aleatoric": th.as_tensor(dec.aleatoric),
        "total": th.as_tensor(dec.total),
        "q_std": q_std.cpu(),
    }


class EnsembleQNetwork(QNetwork):
    def __init__(self, *args, n_heads: int = 5, act_beta: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        del self.q_net  # durch K Köpfe ersetzt
        self.n_heads = n_heads
        self.act_beta = act_beta
        n_actions = int(self.action_space.n)
        self.heads = nn.ModuleList(
            [nn.Sequential(*create_mlp(self.features_dim, n_actions, self.net_arch, self.activation_fn)) for _ in range(n_heads)]
        )

    def all_q(self, obs) -> th.Tensor:
        """Q-Werte aller Köpfe, Form (K, batch, n_actions)."""
        features = self.extract_features(obs, self.features_extractor)
        return th.stack([head(features) for head in self.heads], dim=0)

    def forward(self, obs) -> th.Tensor:
        """Bewertung für die Aktionswahl: Lower Confidence Bound mean - beta * std."""
        q = self.all_q(obs)
        if self.act_beta == 0.0:
            return q.mean(0)
        return q.mean(0) - self.act_beta * q.std(0, unbiased=False)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(n_heads=self.n_heads, act_beta=self.act_beta)
        return data


class EnsembleDQNPolicy(DQNPolicy):
    def __init__(self, *args, n_heads: int = 5, act_beta: float = 0.0, **kwargs) -> None:
        self.n_heads = n_heads
        self.act_beta = act_beta
        super().__init__(*args, **kwargs)

    def make_q_net(self) -> EnsembleQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return EnsembleQNetwork(**net_args, n_heads=self.n_heads, act_beta=self.act_beta).to(self.device)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(n_heads=self.n_heads, act_beta=self.act_beta)
        return data


class EnsembleDQN(DQN):
    policy_aliases = {"MlpPolicy": EnsembleDQNPolicy}  # noqa: RUF012
    q_net: EnsembleQNetwork
    q_net_target: EnsembleQNetwork

    def __init__(self, *args, bootstrap_p: float = 0.5, uncertainty_log_interval: int = 250, **kwargs) -> None:
        self.bootstrap_p = bootstrap_p
        self.uncertainty_log_interval = uncertainty_log_interval
        super().__init__(*args, **kwargs)

    def set_act_beta(self, beta: float) -> None:
        """LCB-Stärke für die Aktionswahl (0 = risikoneutral, >0 = vorsichtig)."""
        self.q_net.act_beta = beta

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        k = self.q_net.n_heads
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            discounts = data.discounts if data.discounts is not None else self.gamma
            if isinstance(discounts, th.Tensor):
                discounts = discounts.view(1, -1)
            rewards = data.rewards.view(1, -1)
            dones = data.dones.view(1, -1)

            with th.no_grad():
                next_q = self.q_net_target.all_q(data.next_observations).max(dim=2).values  # (K, B)
                target = rewards + (1 - dones) * discounts * next_q

            q_all = self.q_net.all_q(data.observations)  # (K, B, A)
            idx = data.actions.long().view(1, -1, 1).expand(k, -1, 1)
            current = q_all.gather(2, idx).squeeze(2)  # (K, B)

            if self.bootstrap_p < 1.0:
                mask = (th.rand_like(current) < self.bootstrap_p).float()
            else:
                mask = th.ones_like(current)
            per_sample = F.smooth_l1_loss(current, target, reduction="none")
            loss = (per_sample * mask).sum() / mask.sum().clamp(min=1.0)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))

        if self._n_updates % self.uncertainty_log_interval < gradient_steps:
            with th.no_grad():
                unc = q_ensemble_uncertainty(q_all.detach())
            for key, val in unc.items():
                self.logger.record(f"ensemble_q/{key}_mean", float(val.mean()))
