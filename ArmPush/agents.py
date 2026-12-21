"""DQN agents with optional probly ensembles. No environment or PyBullet imports.

Variants
    dqn      single Q-network, epsilon-greedy exploration (baseline)
    ens_eps  5-member probly ensemble, epsilon-greedy on the mean Q (control:
             same networks as the probly methods, but uncertainty is not used)
    ens_ts   5-member probly ensemble; at the start of every episode one member
             is sampled and followed for the whole episode (Thompson-style /
             Bootstrapped DQN). Uses ensemble disagreement for deep exploration.
    ens_ucb  5-member probly ensemble; actions maximise mean + beta * sigma,
             where sigma is probly's epistemic standard deviation.

All variants act randomly during the first ``learning_starts`` steps so they
start from the same kind of data. Evaluation is always greedy on the mean Q.
"""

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
    "ens_ts": {"members": 5, "exploration": "sampled_member"},
    "ens_ucb": {"members": 5, "exploration": "ucb"},
}


def network(obs_dim, n_actions, hidden=128):
    """Q-network for flat observations and discrete actions."""
    return nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
    )


class Agent:
    """Environment-independent DQN with optional probly ensemble exploration.

    Args:
        variant: dqn, ens_eps, ens_ts or ens_ucb.
        seed: Seed for network initialisation and exploration.
        obs_dim, n_actions, hidden: Network sizes.
        gamma: Discount factor.
        num_members: Ensemble size (dqn always uses 1).
        learning_rate: Adam learning rate.
        eps_start, eps_end, eps_decay_fraction: Linear epsilon schedule for
            dqn / ens_eps, as a fraction of the total training budget.
        beta: UCB multiplier for ens_ucb.
        target_clip: (low, high) range for TD targets, or None to disable.
            ArmPush rewards are 0/1 with termination on success, so every true
            Q-value lies in [0, 1].
    """

    def __init__(
        self,
        variant,
        seed,
        obs_dim,
        n_actions,
        hidden=128,
        gamma=0.98,
        num_members=5,
        learning_rate=3e-4,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_fraction=0.5,
        beta=1.0,
        target_clip=(0.0, 1.0),
    ):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {list(VARIANTS)}.")
        self.variant = variant
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.gamma, self.seed, self.beta = gamma, seed, beta
        self.target_clip = tuple(target_clip) if target_clip is not None else None
        self.eps_start, self.eps_end, self.eps_decay_fraction = eps_start, eps_end, eps_decay_fraction
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.k = 1 if variant == "dqn" else num_members
        self.model = ensemble(network(obs_dim, n_actions, hidden), num_members=self.k, reset_params=True)
        self.members = list(self.model)
        self.targets = [copy.deepcopy(m).eval() for m in self.members]
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=learning_rate) for m in self.members]
        self.active_member = 0

    # ------------------------------------------------------------ uncertainty
    def values(self, obs):
        """Return per-action mean Q-values and probly epistemic standard deviations."""
        with torch.no_grad():
            rep = representer(self.model).predict(torch.as_tensor(obs).float().reshape(1, -1))
            mean = rep.tensor.mean(dim=rep.sample_axis).reshape(-1)
            if self.k == 1:
                sigma = torch.zeros_like(mean)
            else:
                sigma = SecondOrderVarianceDecomposition(rep).epistemic.clamp(min=0).sqrt().reshape(-1)
        return mean.numpy(), sigma.numpy()

    def member_values(self, obs, i):
        """Q-values of a single ensemble member."""
        with torch.no_grad():
            return self.members[i](torch.as_tensor(obs).float().reshape(1, -1)).reshape(-1).numpy()

    # ---------------------------------------------------------------- acting
    def epsilon(self, step, total_steps):
        frac = min(1.0, step / max(1, total_steps * self.eps_decay_fraction))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def begin_episode(self):
        """Called at every episode start; ens_ts samples the member to follow."""
        self.active_member = int(self.rng.integers(self.k))

    def select_action(self, obs, *, explore=False, step=1, total_steps=1, learning_starts=0):
        """Choose an action and return decision diagnostics.

        With ``explore=False`` the action is always greedy on the mean Q-value.
        """
        mean, sigma = self.values(obs)
        greedy = int(mean.argmax())
        mode = "greedy"
        if not explore:
            action = greedy
        elif step <= learning_starts:
            action, mode = int(self.rng.integers(self.n_actions)), "warmup"
        elif self.variant in ("dqn", "ens_eps"):
            if self.rng.random() < self.epsilon(step, total_steps):
                action, mode = int(self.rng.integers(self.n_actions)), "epsilon"
            else:
                action = greedy
        elif self.variant == "ens_ts":
            action, mode = int(self.member_values(obs, self.active_member).argmax()), "sampled_member"
        else:  # ens_ucb
            action, mode = int((mean + self.beta * sigma).argmax()), "ucb"
        return action, dict(
            mode=mode,
            action=action,
            greedy=greedy,
            changed_from_greedy=int(action != greedy),
            q=float(mean[action]),
            sigma=float(sigma[action]),
            mean_sigma=float(sigma.mean()),
        )

    def act(self, obs, **kwargs):
        """Integer action; greedy unless ``explore=True`` is passed."""
        return self.select_action(obs, **kwargs)[0]

    # -------------------------------------------------------------- learning
    def update(self, s, a, r, ns, done, masks):
        """One masked double-DQN update for every member. Inputs are numpy batches."""
        s, ns = torch.as_tensor(s).float(), torch.as_tensor(ns).float()
        a = torch.as_tensor(a).long()
        r, done, masks = (torch.as_tensor(x).float() for x in (r, done, masks))
        losses = []
        for i, (member, target, opt) in enumerate(zip(self.members, self.targets, self.optimizers)):
            with torch.no_grad():
                next_a = member(ns).argmax(1, keepdim=True)
                y = r + self.gamma * (1 - done) * target(ns).gather(1, next_a).squeeze(1)
                if self.target_clip is not None:
                    # True Q-values lie in this range, so a target outside it can only be
                    # an overestimate; clipping stops overestimates from feeding back.
                    y = y.clamp(*self.target_clip)
            pred = member(s).gather(1, a[:, None]).squeeze(1)
            m = masks[:, i]
            loss = (nn.functional.smooth_l1_loss(pred, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(member.parameters(), 10)
            opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def sync(self):
        """Copy online weights into the target networks."""
        for m, t in zip(self.members, self.targets):
            t.load_state_dict(m.state_dict())

    def soft_update(self, tau):
        """Move every target network a fraction ``tau`` towards its online network."""
        with torch.no_grad():
            for m, t in zip(self.members, self.targets):
                for pm, pt in zip(m.parameters(), t.parameters()):
                    pt.mul_(1 - tau).add_(pm, alpha=tau)

    def q_stats(self, obs_batch):
        """Mean and max Q-value over states and actions, per member and overall (for monitoring)."""
        with torch.no_grad():
            q = torch.stack([m(torch.as_tensor(obs_batch).float()) for m in self.members])
        return dict(q_mean=float(q.mean()), q_max=float(q.max()))

    # ----------------------------------------------------------- persistence
    def save(self, path, config):
        torch.save(
            dict(
                format_version=1,
                variant=self.variant,
                members=[m.state_dict() for m in self.members],
                config=config,
                architecture=dict(obs_dim=self.obs_dim, n_actions=self.n_actions, hidden=self.hidden),
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        cfg = data.get("config", {})
        agent = cls(data["variant"], cfg.get("seed", 0), **data["architecture"], num_members=len(data["members"]))
        for member, state in zip(agent.members, data["members"]):
            member.load_state_dict(state)
        agent.sync()
        return agent


def make_agent(env, variant="dqn", seed=7, **kwargs):
    """Create an agent sized for any env exposing obs_dim and n_actions."""
    return Agent(variant, seed, obs_dim=env.obs_dim, n_actions=env.n_actions, **kwargs)
