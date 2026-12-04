"""Action-selection strategies for reinforcement learning agents."""

import torch


def greedy_action(q_values: torch.Tensor) -> torch.Tensor:
    """Select the highest-valued action from raw Q-values."""
    return torch.argmax(q_values, dim=-1)


def epsilon_greedy_action(
    q_values: torch.Tensor,
    epsilon: float,
    *,
    seed: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select greedy actions or uniformly random actions with probability epsilon."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0.0 and 1.0")
    if seed is not None and generator is not None:
        raise ValueError("seed and generator are mutually exclusive")

    if seed is not None:
        generator = torch.Generator(device=q_values.device)
        generator.manual_seed(seed)

    greedy_actions = greedy_action(q_values)
    if epsilon == 0.0:
        return greedy_actions

    random_shape = q_values.shape[:-1]
    random_actions = torch.randint(
        q_values.shape[-1],
        random_shape,
        generator=generator,
        device=q_values.device,
    )
    if epsilon == 1.0:
        return random_actions

    explore = torch.rand(
        random_shape,
        generator=generator,
        device=q_values.device,
    ) < epsilon
    return torch.where(explore, random_actions, greedy_actions)
