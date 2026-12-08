"""Reusable DQN agents. No Curling, PyBullet, or environment imports are required."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from probly.method.ensemble import ensemble
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.representer import representer

VARIANTS = {
    "dqn": {"members": 1, "exploration": "epsilon"},
    "ens_eps": {"members": 5, "exploration": "epsilon"},
    "ens_ucb": {"members": 5, "exploration": "epsilon_then_ucb"},
}


def network(obs_dim=39, n_actions=45, hidden=64):
    """Build a Q-network for flat observations and discrete actions."""
    return nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
    )


class Agent:
    """Environment-independent DQN with optional probly ensemble exploration.

    Args:
        variant: One of dqn, ens_eps, or ens_ucb (epsilon-to-UCB switch).
        seed: Network initialization seed.
        obs_dim: Number of flat observation values.
        n_actions: Number of discrete actions.
        hidden: Width of each hidden layer.
        gamma: Discount factor for Bellman targets.
        num_members: Ensemble size; dqn always uses one member.
        learning_rate: Adam learning rate.
    """

    def __init__(
        self, variant, seed, obs_dim=39, n_actions=45, hidden=64, gamma=1.0, num_members=5, learning_rate=3e-4
    ):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if min(obs_dim, n_actions, hidden, num_members) < 1:
            raise ValueError("Network dimensions and member count must be positive.")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between zero and one.")
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.gamma, self.seed = gamma, seed
        self.rng = np.random.default_rng(seed)
        self.checkpoint_actions = None
        torch.manual_seed(seed)
        self.variant = variant
        self.k = 1 if variant == "dqn" else num_members
        self.model = ensemble(network(obs_dim, n_actions, hidden), num_members=self.k, reset_params=True)
        self.members = list(self.model)
        self.targets = [copy.deepcopy(m).eval() for m in self.members]
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=learning_rate) for m in self.members]

    def values(self, obs):
        """Return per-action mean Q-values and epistemic standard deviations."""
        if np.asarray(obs).shape != (self.obs_dim,):
            raise ValueError(f"Expected observation shape ({self.obs_dim},).")
        with torch.no_grad():
            rep = representer(self.model).predict(torch.as_tensor(obs).float().reshape(1, -1))
            mean = rep.tensor.mean(dim=rep.sample_axis).reshape(-1)
            if self.k == 1:
                sigma = torch.zeros_like(mean)
            else:
                sigma = SecondOrderVarianceDecomposition(rep).epistemic.clamp(min=0).sqrt().reshape(-1)
        return mean.numpy(), sigma.numpy()

    def update(self, batch):
        """Apply one masked Bellman update to each trainable member."""
        s, a, r, ns, done, masks = map(np.array, zip(*batch))
        s, ns = torch.tensor(s).float(), torch.tensor(ns).float()
        a = torch.tensor(a).long()
        r, done, masks = torch.tensor(r).float(), torch.tensor(done).float(), torch.tensor(masks).float()
        losses = []
        for i, (member, target, opt) in enumerate(zip(self.members, self.targets, self.optimizers)):
            with torch.no_grad():
                y = r + self.gamma * (1 - done) * target(ns).max(1).values
            pred = member(s).gather(1, a[:, None]).squeeze(1)
            loss = (nn.functional.smooth_l1_loss(pred, y, reduction="none") * masks[:, i]).sum() / masks[
                :, i
            ].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(member.parameters(), 10)
            opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def sync(self):
        """Copy learned weights to the separate target networks."""
        for m, t in zip(self.members, self.targets):
            t.load_state_dict(m.state_dict())

    def select_action(self, obs, *, explore=False, step=1, total_steps=1200, beta=1.0, switch_fraction=0.3, rng=None):
        """Select an action and return diagnostics without touching an environment.

        Args:
            obs: Flat observation vector.
            explore: Enable the configured exploration rule during training.
            step: One-based training step.
            total_steps: Budget used by epsilon decay and the UCB switch.
            beta: UCB standard-deviation multiplier.
            switch_fraction: Fraction of the budget before UCB starts.
            rng: Optional generator, shared with replay masks for legacy parity.

        Returns:
            A discrete action index and a dictionary of decision diagnostics.
        """
        if total_steps <= 0 or not 0 <= switch_fraction <= 1:
            raise ValueError("Invalid exploration schedule.")
        rng = self.rng if rng is None else rng
        mean, sigma = self.values(obs)
        greedy = int(mean.argmax())
        ucb = explore and self.variant == "ens_ucb" and step > total_steps * switch_fraction
        epsilon = max(0.1, 1 - 0.9 * step / (total_steps * 0.6))
        if ucb:
            action = int((mean + beta * sigma).argmax())
        elif explore and rng.random() < epsilon:
            action = int(rng.integers(self.n_actions))
        else:
            action = greedy
        return action, dict(
            ucb=int(ucb),
            action=action,
            greedy=greedy,
            changed_by_ucb=int(ucb and action != greedy),
            q=float(mean[action]),
            sigma=float(sigma[action]),
        )

    def act(self, obs, **kwargs):
        """Return an integer action; greedy by default, exploratory if requested."""
        return self.select_action(obs, **kwargs)[0]

    def save(self, path, config, action_values=None):
        """Save inference weights and dimensions; replay and optimizer are excluded."""
        payload = dict(
            format_version=2,
            variant=self.variant,
            members=[m.state_dict() for m in self.members],
            config=config,
            architecture=dict(obs_dim=self.obs_dim, n_actions=self.n_actions, hidden=self.hidden, gamma=self.gamma),
        )
        if action_values is not None:
            payload["actions"] = np.asarray(action_values).tolist()
        torch.save(payload, path)

    @classmethod
    def load(cls, path):
        """Load a new checkpoint or an original SlideStop model.pt for inference."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        first = data["members"][0]
        config = data.get("config", {})
        arch = data.get(
            "architecture",
            dict(
                obs_dim=first["0.weight"].shape[1],
                n_actions=first["4.weight"].shape[0],
                hidden=first["0.weight"].shape[0],
                gamma=config.get("gamma", 1.0),
            ),
        )
        agent = cls(data["variant"], config.get("seed", 0), **arch, num_members=len(data["members"]))
        if len(data["members"]) != agent.k:
            raise ValueError("Checkpoint member count does not match the variant.")
        for member, state in zip(agent.members, data["members"]):
            member.load_state_dict(state)
        agent.sync()
        agent.checkpoint_actions = data.get("actions")
        return agent


def make_agent(env, variant="dqn", seed=7, **kwargs):
    """Create an untrained agent using dimensions exposed by any compatible env."""
    return Agent(variant, seed, obs_dim=env.obs_dim, n_actions=env.n_actions, **kwargs)
