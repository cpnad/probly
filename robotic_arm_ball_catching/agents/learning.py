"""Single-batch Deep Q-Network learning updates."""

import torch
from torch import nn

from .replay_buffer import TransitionBatch


def compute_bellman_targets(
    target_network: nn.Module,
    batch: TransitionBatch,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute bootstrapped targets, masking only terminated transitions."""
    with torch.no_grad():
        next_q_values = target_network(batch.next_states).max(dim=1).values
        rewards = batch.rewards.to(device=next_q_values.device, dtype=next_q_values.dtype)
        not_terminated = (~batch.terminated).to(
            device=next_q_values.device, dtype=next_q_values.dtype
        )
        return rewards + gamma * next_q_values * not_terminated


def dqn_update(
    online_network: nn.Module,
    target_network: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: TransitionBatch,
    gamma: float = 0.99,
) -> float:
    """Apply one Huber-loss DQN update and return the scalar loss."""
    q_values = online_network(batch.states)
    actions = batch.actions.to(device=q_values.device, dtype=torch.long)
    predicted_q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    targets = compute_bellman_targets(target_network, batch, gamma).to(
        device=predicted_q_values.device, dtype=predicted_q_values.dtype
    )

    loss = nn.SmoothL1Loss()(predicted_q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
