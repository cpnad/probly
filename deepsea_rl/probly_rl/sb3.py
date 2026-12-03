"""probly uncertainty for algorithms from stable-baselines3 (PPO, SAC, ...).

UCB in the action choice needs our own DQN. For other algorithms probly can dock on at two places:

1. :class:`WorldModelBonus` (any algorithm): a probly ensemble learns to predict the next state and
   the reward from (state, action). Where its members disagree, the agent has not been yet; that
   disagreement becomes an exploration bonus on the reward. A general form of the uncertainty
   wrapper of the glucose project (``glucose_rl/wrappers.py`` in the branch ``simglucose``): the
   bonus is ``beta * min(sigma / running mean of sigma, clip)``, with warm-up and linear decay.
2. :class:`OptimisticSAC` (continuous actions): Optimistic Actor-Critic (Ciosek et al., 2019). SAC
   already has several critics; probly turns their predictions into a sample and gives sigma. The
   exploration action is shifted along the gradient of the upper bound mean + beta_ub * sigma,
   learning stays on SAC's pessimistic minimum. Acting optimistically, learning cautiously.

stable-baselines3 is only imported by this module, not by ``probly_rl`` itself.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
import torch
from torch import nn

from probly.method.ensemble import ensemble
from probly.representation.sample.torch import TorchSample
from probly_rl.adapters.ensemble import mlp, sigma_of

if TYPE_CHECKING:
    from stable_baselines3.common.noise import ActionNoise

    from probly_rl.env import Env


# ---------------------------------------------------------------- our environments as gymnasium
class GymFromEnv(gym.Env):
    """A :class:`probly_rl.env.Env` (e.g. Deep Sea from ``envs.py``) as a gymnasium environment."""

    def __init__(self, env: Env) -> None:
        """Box observations of size ``obs_dim``, ``n_actions`` discrete actions."""
        super().__init__()
        self.inner = env
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (env.obs_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(env.n_actions)
        self._episode = 0
        self._t = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:  # noqa: ARG002
        """Start an episode; without ``seed`` the episodes are numbered."""
        super().reset(seed=seed)
        self._episode = seed if seed is not None else self._episode + 1
        self._t = 0
        return np.asarray(self.inner.reset(self._episode), np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """One step; truncated after ``max_episode_steps``."""
        obs, r, term, trunc = self.inner.step(int(action))
        self._t += 1
        trunc = trunc or (self._t >= self.inner.max_episode_steps and not term)
        return np.asarray(obs, np.float32), float(r), bool(term), bool(trunc), {}


def to_gym(env: Env | gym.Env) -> gym.Env:
    """Gymnasium environments unchanged, our ``Env`` objects wrapped in :class:`GymFromEnv`."""
    return env if isinstance(env, gym.Env) else GymFromEnv(env)


# ---------------------------------------------------------------- 1. world model bonus
class WorldModelBonus(gym.Wrapper):
    """Exploration bonus from the disagreement of a probly world model, for any algorithm.

    Every ``train_every`` steps the K members are trained on the transitions seen so far (inputs and
    targets standardized with the statistics of the buffer). sigma is the mean over the output
    dimensions of probly's epistemic standard deviation, in standardized units. The bonus starts
    after ``warmup`` steps and falls linearly to 0 by ``decay_steps`` (0 = no decay). ``info``
    carries ``bonus``, ``sigma`` and the original ``env_reward``.
    """

    def __init__(
        self,
        env: gym.Env,
        beta: float = 0.05,
        num_members: int = 5,
        hidden: int = 64,
        clip: float = 3.0,
        warmup: int = 1_000,
        decay_steps: int = 0,
        train_every: int = 250,
        train_steps: int = 50,
        batch_size: int = 128,
        buffer_size: int = 100_000,
        momentum: float = 0.001,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        """Wrap ``env``; discrete actions are one-hot encoded, Box actions used as they are."""
        super().__init__(env)
        self.beta, self.clip, self.warmup, self.decay_steps = beta, clip, warmup, decay_steps
        self.train_every, self.train_steps, self.batch_size, self.momentum = train_every, train_steps, batch_size, momentum
        obs_dim = int(np.prod(env.observation_space.shape))
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete)
        act_dim = int(env.action_space.n) if self.discrete else int(np.prod(env.action_space.shape))
        self.in_dim, self.out_dim = obs_dim + act_dim, obs_dim + 1  # predicts the state change and the reward
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.members: nn.ModuleList = ensemble(mlp(self.in_dim, hidden, self.out_dim, 2), num_members=num_members,
                                               reset_params=True)
        self.optimizer = torch.optim.Adam(self.members.parameters(), lr=lr)
        self.x = np.zeros((buffer_size, self.in_dim), np.float32)
        self.y = np.zeros((buffer_size, self.out_dim), np.float32)
        self.size, self.pos, self.steps = 0, 0, 0
        self.stats: tuple[np.ndarray, ...] | None = None  # mean and std of inputs and targets
        self.sigma_running: float | None = None
        self._obs: np.ndarray | None = None

    def _input(self, obs: np.ndarray, action: Any) -> np.ndarray:  # noqa: ANN401
        if self.discrete:
            a = np.zeros(self.in_dim - obs.size, np.float32)
            a[int(action)] = 1.0
        else:
            a = np.asarray(action, np.float32).ravel()
        return np.concatenate([np.asarray(obs, np.float32).ravel(), a])

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:  # noqa: ANN401
        """Reset and remember the first observation."""
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def sigma(self, x: np.ndarray) -> float:
        """Epistemic sigma of the members for one input, in standardized units."""
        if self.stats is None:
            return float("nan")
        mx, sx, _, _ = self.stats
        xt = torch.from_numpy(((x - mx) / sx)[None].astype(np.float32))
        with torch.no_grad():
            preds = torch.stack([m(xt) for m in self.members], dim=-1)  # (1, out, K)
        return float(sigma_of(TorchSample(preds, sample_dim=-1)).mean())

    def beta_now(self) -> float:
        """beta after the linear decay."""
        if self.decay_steps <= 0:
            return self.beta
        return self.beta * max(0.0, 1.0 - self.steps / self.decay_steps)

    def _train(self) -> None:
        x, y = self.x[: self.size], self.y[: self.size]
        mx, sx = x.mean(0), x.std(0) + 1e-6
        my, sy = y.mean(0), y.std(0) + 1e-6
        self.stats = (mx, sx, my, sy)
        xn, yn = torch.from_numpy((x - mx) / sx), torch.from_numpy((y - my) / sy)
        for _ in range(self.train_steps):
            loss = 0.0
            for m in self.members:  # every member its own minibatch: keeps the members different
                idx = torch.from_numpy(self.rng.integers(0, self.size, min(self.batch_size, self.size)))
                loss = loss + ((m(xn[idx]) - yn[idx]) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:  # noqa: ANN401
        """Step, add the bonus, store the transition, train the world model now and then."""
        assert self._obs is not None, "call reset() first"
        x = self._input(self._obs, action)
        obs, r, term, trunc, info = self.env.step(action)
        self.x[self.pos] = x
        self.y[self.pos] = np.concatenate([np.asarray(obs, np.float32).ravel() - x[: self.out_dim - 1], [r]])
        self.pos = (self.pos + 1) % len(self.x)
        self.size = min(self.size + 1, len(self.x))
        self.steps += 1
        if self.steps % self.train_every == 0 and self.size >= self.batch_size:
            self._train()
        sig = self.sigma(x)
        bonus = 0.0
        if np.isfinite(sig):
            self.sigma_running = sig if self.sigma_running is None else self.sigma_running + self.momentum * (
                sig - self.sigma_running)
            if self.steps >= self.warmup:
                bonus = self.beta_now() * min(sig / max(self.sigma_running, 1e-12), self.clip)
        info.update({"bonus": bonus, "sigma": sig, "env_reward": r})
        self._obs = obs
        return obs, float(r) + bonus, term, trunc, info


# ---------------------------------------------------------------- 2. optimistic actor-critic
class OptimisticSAC(SAC):
    """SAC with Optimistic Actor-Critic exploration (Ciosek, Vuong, Loftin, Hofmann, 2019).

    The exploration policy is a Gaussian with SAC's spread, but its mean is shifted by
    ``sqrt(2 * delta) * Sigma grad / ||grad||_Sigma``, where grad is the gradient of the upper bound
    Q_UB = mean + beta_ub * sigma over the critics with respect to the (pre-tanh) action and Sigma
    the diagonal covariance of the policy. sigma comes from probly's variance decomposition of the
    critics' predictions. Learning is unchanged (SAC's minimum over the critics). Use more than
    the default 2 critics via ``policy_kwargs={"n_critics": K}`` for a better sigma.
    """

    def __init__(self, *args: Any, beta_ub: float = 4.66, delta: float = 23.53, **kwargs: Any) -> None:  # noqa: ANN401
        """SAC's arguments plus the OAC parameters (defaults from the paper)."""
        super().__init__(*args, **kwargs)
        self.beta_ub, self.delta = beta_ub, delta

    def _sample_action(
        self,
        learning_starts: int,
        action_noise: ActionNoise | None = None,
        n_envs: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.num_timesteps < learning_starts or self.delta <= 0:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        obs, _ = self.policy.obs_to_tensor(self._last_obs)
        with torch.no_grad():
            mean, log_std, _ = self.actor.get_action_dist_params(obs)
        pre = mean.detach().clone().requires_grad_(True)  # (n_envs, act_dim), before tanh
        values = torch.stack(self.critic(obs, torch.tanh(pre)), dim=-1)  # (n_envs, 1, n_critics)
        sample = TorchSample(values, sample_dim=-1)
        upper = values.mean(-1) + self.beta_ub * sigma_of(sample)
        grad = torch.autograd.grad(upper.sum(), pre)[0]
        # sigma = sqrt(variance) has no finite gradient where the critics agree exactly; no shift there
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        var = log_std.exp().detach() ** 2
        norm = torch.sqrt((grad * grad * var).sum(-1, keepdim=True)) + 1e-8
        shifted = pre.detach() + math.sqrt(2 * self.delta) * var * grad / norm
        scaled = torch.tanh(shifted + var.sqrt() * torch.randn_like(shifted)).cpu().numpy()
        if action_noise is not None:
            scaled = np.clip(scaled + action_noise(), -1, 1)
        return self.policy.unscale_action(scaled), scaled
