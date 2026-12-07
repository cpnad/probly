"""DQN agent whose exploration is driven by a probly uncertainty method.

Minimal use::

    import gymnasium as gym
    from probly_rl import UncertaintyDQN

    agent = UncertaintyDQN(gym.make("CartPole-v1"), uncertainty="ensemble", explore="switch")
    result = agent.learn()
    action = agent.act(obs)  # greedy

What can be swapped without touching this file:

- the environment: anything with the small :class:`~probly_rl.env.Env` interface, or Gymnasium;
- the network: ``net=`` an ``nn.Module`` or a function ``(obs_dim, n_actions) -> nn.Module``;
- the uncertainty method: ``uncertainty=`` a registered name or an
  :class:`~probly_rl.adapters.UncertaintyAdapter` instance;
- the exploration rule: ``explore=`` a mode name or a function ``probly sample -> actions``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import copy
from dataclasses import asdict
import random
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from probly.representation.sample.torch import TorchSample
from probly_rl.adapters import ADAPTERS, UncertaintyAdapter, sigma_of
from probly_rl.config import AgentConfig, RunResult
from probly_rl.env import Env, as_env
from probly_rl.replay import PrioritizedReplayBuffer, ReplayBuffer

if TYPE_CHECKING:
    from pathlib import Path

try:  # once the action deciders are part of probly, use them from there
    from probly.decider import (  # ty: ignore
        action_from_ids,
        action_from_mean,
        action_from_thompson,
        action_from_thompson_ucb,
        action_from_ucb,
    )
except ImportError:
    from probly_contrib.decider_action import (
        action_from_ids,
        action_from_mean,
        action_from_thompson,
        action_from_thompson_ucb,
        action_from_ucb,
    )

ExploreRule = Callable[[TorchSample], Any]
NetSpec = nn.Module | Callable[[int, int], nn.Module]
EXPLORE_MODES = ("eps", "ucb", "switch", "thompson")
UCB_SCALES = ("none", "sigma", "gap")
DIRECTED_RULES = ("ucb", "ids", "thompson_ucb")
CHECKPOINT_FORMAT = 1


def _net_factory(net: NetSpec | None, obs_dim: int, n_actions: int) -> Callable[[], nn.Module] | None:
    """Turn ``net`` into a function returning a fresh network on every call (or None for the default)."""
    if net is None:
        return None
    if isinstance(net, nn.Module):
        calls = 0

        def from_module() -> nn.Module:
            nonlocal calls
            calls += 1
            new = copy.deepcopy(net)
            if calls > 1:  # e.g. the prior network: same architecture, new weights
                for m in new.modules():
                    if hasattr(m, "reset_parameters"):
                        m.reset_parameters()
            return new

        return from_module
    return lambda: net(obs_dim, n_actions)


class UncertaintyDQN:
    """DQN with replay and target networks; exploration from probly uncertainty.

    Args:
        env: Environment with discrete actions (:class:`~probly_rl.env.Env` or Gymnasium).
        uncertainty: Name in :data:`probly_rl.adapters.ADAPTERS` ("ensemble", "dropout",
            "subensemble", ...) or a ready :class:`~probly_rl.adapters.UncertaintyAdapter`.
        net: Q-network as ``nn.Module`` or function ``(obs_dim, n_actions) -> nn.Module``.
            Default: an MLP with ``config.layers`` hidden layers of width ``config.hidden``.
        explore: "eps" (epsilon-greedy on the mean), "ucb" (mean + beta * sigma), "switch"
            (epsilon-greedy for ``switch_frac`` of the budget, then UCB), "thompson" (follow one
            member per episode), or a function mapping a probly sample (1, A, K) to actions.
        config: Hyperparameters, see :class:`~probly_rl.config.AgentConfig`.
        eval_env: Separate environment for greedy evaluation. Default: a deep copy of ``env``.
        seed: Seeds Python, NumPy and torch (global state) before the model is built, for exact
            reproducibility. ``None`` leaves the global random state alone.
        num_members: Overrides ``config.num_members`` (ensemble; 1 gives plain DQN) or
            ``config.mc_samples`` (dropout).
        prior_scale: Overrides ``config.prior_scale`` (0 switches the prior networks off).
        name: Label stored in the result as ``variant``.
        device: Torch device for the networks, e.g. "cpu", "cuda" or "mps".
        fallback: Safety controller ``obs -> action``. It acts instead of the agent when sigma of the
            chosen action is above the ``config.fallback_quantile`` of recent sigmas (or at that rate at
            random with ``config.fallback_rule="random"``), in training and, with ``config.fallback_eval``,
            in the greedy evaluation. ``RunResult.fallback_steps`` counts its training steps.
    """

    def __init__(
        self,
        env: Env | Any,  # noqa: ANN401
        *,
        uncertainty: str | UncertaintyAdapter = "ensemble",
        net: NetSpec | None = None,
        explore: str | ExploreRule = "switch",
        config: AgentConfig | None = None,
        eval_env: Env | Any | None = None,  # noqa: ANN401
        seed: int | None = 0,
        num_members: int | None = None,
        prior_scale: float | None = None,
        name: str | None = None,
        device: torch.device | str = "cpu",
        fallback: Callable[[np.ndarray], int] | None = None,
    ) -> None:
        """Build the model, target network, optimizer and replay buffer (see class docstring)."""
        if isinstance(explore, str) and explore not in EXPLORE_MODES:
            msg = f"explore must be one of {EXPLORE_MODES} or a function, got {explore!r}."
            raise ValueError(msg)
        self.cfg = config if config is not None else AgentConfig()
        self.seed = seed
        self.explore = explore
        self.device = torch.device(device)
        self.name = name or (uncertainty if isinstance(uncertainty, str) else type(uncertainty).__name__)
        self._settings = {
            "uncertainty": uncertainty if isinstance(uncertainty, str) else None,
            "explore": explore if isinstance(explore, str) else None,
            "num_members": num_members,
            "prior_scale": prior_scale,
            "name": self.name,
            "seed": seed,
        }
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)  # noqa: NPY002
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.env = as_env(env)
        self.eval_env = as_env(eval_env) if eval_env is not None else as_env(copy.deepcopy(env))
        if isinstance(uncertainty, UncertaintyAdapter):
            self.model = uncertainty
        else:
            if uncertainty not in ADAPTERS:
                msg = f"Unknown uncertainty {uncertainty!r}. Registered: {', '.join(ADAPTERS)}."
                raise KeyError(msg)
            factory = _net_factory(net, self.env.obs_dim, self.env.n_actions)
            self.model = ADAPTERS[uncertainty](
                self.env.obs_dim, self.env.n_actions, self.cfg, factory, num_members, prior_scale
            )
        if explore == "thompson" and not self.model.consistent_members:
            msg = (
                f"Thompson sampling needs members that stay the same over an episode; "
                f"{type(self.model).__name__} draws fresh samples on every call. Use 'ucb' or 'switch'."
            )
            raise ValueError(msg)
        if self.cfg.target_bonus > 0 and not self.model.supports_target_bonus:
            msg = f"{type(self.model).__name__} does not support target_bonus; use the ensemble or subensemble adapter."
            raise ValueError(msg)
        if self.cfg.n_step < 1:
            msg = f"n_step must be at least 1, got {self.cfg.n_step}."
            raise ValueError(msg)
        if self.cfg.ucb_scale not in UCB_SCALES:
            msg = f"ucb_scale must be one of {UCB_SCALES}, got {self.cfg.ucb_scale!r}."
            raise ValueError(msg)
        if self.cfg.directed not in DIRECTED_RULES:
            msg = f"directed must be one of {DIRECTED_RULES}, got {self.cfg.directed!r}."
            raise ValueError(msg)
        if self.cfg.directed == "thompson_ucb" and not self.model.consistent_members:
            msg = f"directed='thompson_ucb' follows one member per episode; {type(self.model).__name__} cannot."
            raise ValueError(msg)
        if self.cfg.eps_repeat_mu != 0 and self.cfg.eps_repeat_mu <= 1:
            msg = f"eps_repeat_mu must be 0 (off) or larger than 1, got {self.cfg.eps_repeat_mu}."
            raise ValueError(msg)
        if (self.cfg.target_pessimism > 0 or self.cfg.per_alpha > 0) and not self.model.supports_target_bonus:
            msg = (f"target_pessimism and per_alpha need an ensemble; {type(self.model).__name__} does not "
                   "support them. Use the ensemble or subensemble adapter.")
            raise ValueError(msg)
        if self.cfg.bootstrap_action not in ("own", "mean"):
            msg = f"bootstrap_action must be 'own' or 'mean', got {self.cfg.bootstrap_action!r}."
            raise ValueError(msg)
        if self.cfg.bootstrap_action == "mean" and not self.model.supports_target_bonus:
            msg = f"bootstrap_action='mean' needs an ensemble; {type(self.model).__name__} does not support it."
            raise ValueError(msg)
        if self.cfg.fallback_rule not in ("sigma", "random"):
            msg = f"fallback_rule must be 'sigma' or 'random', got {self.cfg.fallback_rule!r}."
            raise ValueError(msg)
        if fallback is not None and self.cfg.fallback_rule == "sigma" and self.model.num_members < 2:
            msg = "fallback_rule='sigma' needs an ensemble (sigma); use fallback_rule='random' for a single network."
            raise ValueError(msg)
        self.fallback = fallback
        self._fb_sigmas: deque[float] = deque(maxlen=max(1, self.cfg.fallback_window))
        self._fb_threshold = float("inf")
        self._fb_rng = np.random.default_rng(None if seed is None else seed + 7_777)
        self._arms = [float(x) for x in self.cfg.beta_arms.replace("/", ",").split(",") if x.strip()]
        if self._arms and (len(self._arms) < 2 or min(self._arms) < 0):
            msg = f"beta_arms needs at least two values >= 0, got {self.cfg.beta_arms!r}."
            raise ValueError(msg)
        if self._arms and self.model.num_members < 2:
            msg = "beta_arms needs an ensemble (sigma)."
            raise ValueError(msg)
        self._arm_returns: list[deque[float]] = [deque(maxlen=max(1, self.cfg.bandit_window)) for _ in self._arms]
        self._arm = 0
        if not 0.0 <= self.cfg.n_step_frac <= 1.0:
            msg = f"n_step_frac must lie in [0, 1], got {self.cfg.n_step_frac}."
            raise ValueError(msg)
        self.model.to(self.device)
        self.target = self.model.copy()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        capacity = min(self.cfg.buffer_size, self.cfg.total_steps)
        if self.cfg.per_alpha > 0:
            self.buffer = PrioritizedReplayBuffer(capacity, self.env.obs_dim, self.model.mask_dim, self.cfg.per_alpha)
        else:
            self.buffer = ReplayBuffer(capacity, self.env.obs_dim, self.model.mask_dim)
        self.switch_step = int(self.cfg.switch_frac * self.cfg.total_steps)
        self.n_step_end = int(self.cfg.n_step_frac * self.cfg.total_steps)  # one-step returns after this step
        self.steps_done = 0
        self.result = RunResult(self.env.name, self.name, seed, self.cfg.total_steps, config=asdict(self.cfg))
        self._episode: dict[str, Any] | None = None  # state of the running episode between learn() calls
        self.sigma_running: float | None = None  # ucb_scale: running mean of sigma over visited states
        self.gap_running: float | None = None  # ucb_scale="gap": running mean of the gap best - second best
        self._repeat_left, self._repeat_action = 0, 0  # eps_repeat_mu: random action still to be repeated

    # ------------------------------------------------------------------ acting
    def _tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(obs, np.float32)).unsqueeze(0).to(self.device)

    def epsilon(self, step: int) -> float:
        """Epsilon of the epsilon-greedy schedule at global step ``step``."""
        cfg = self.cfg
        frac = min(1.0, step / max(1, cfg.eps_decay_frac * cfg.total_steps))
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    def act(self, obs: np.ndarray, explore: bool = False, member: int = 0) -> int:
        """Action for one observation.

        ``explore=False`` gives the greedy action (deployment). ``explore=True`` applies the
        exploration rule at the current point of the schedule; ``member`` is the Thompson member.
        """
        encode = getattr(self.env, "_encode", None)  # Gymnasium: flatten Box, one-hot Discrete observations
        if encode is not None:
            obs = encode(obs)
        if not explore:
            with torch.no_grad():
                return self.model.greedy_action(self._tensor(obs))
        return self._act(np.asarray(obs, np.float32), max(1, self.steps_done), member)[0]

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[int, None]:
        """Action for ``obs`` in the style of stable-baselines3: ``action, _ = agent.predict(obs)``.

        ``deterministic=True`` gives the greedy action of the ensemble mean, ``False`` the exploring one.
        """
        return self.act(obs, explore=not deterministic), None

    def _act(self, obs: np.ndarray, step: int, member: int) -> tuple[int, float]:
        x = self._tensor(obs)
        mode = self.explore
        if mode == "switch":
            mode = "ucb" if step >= self.switch_step else "eps"
        with torch.no_grad():
            if self.model.num_members > 1:
                sample = self.model.sample(x)  # probly sample, tensor (1, A, K)
                sig = float(sigma_of(sample).mean())
                beta = self.beta_now()
                if mode == "ucb" and self._arms and beta == 0.0:  # bandit arm "no exploration": follow the mean
                    return int(action_from_mean(sample)[0]), sig
                if callable(mode):
                    return int(mode(sample)[0]), sig
                if self.cfg.ucb_scale != "none":
                    self._update_running(sample)
                    if mode == "ucb":
                        return self._scaled_ucb(sample), sig
                if mode == "ucb" and self.cfg.directed == "ids":
                    return int(action_from_ids(sample, lam=self.cfg.ids_lambda)[0]), sig
                if mode == "ucb" and self.cfg.directed == "thompson_ucb":
                    return int(action_from_thompson_ucb(sample, beta=beta, member=member)[0]), sig
                if mode == "ucb":
                    return int(action_from_ucb(sample, beta=beta)[0]), sig
                if mode == "thompson":
                    return int(action_from_thompson(sample, member=member)[0]), sig
                greedy = int(action_from_mean(sample)[0])
            else:  # a single network has no sigma: always epsilon-greedy
                greedy, sig = self.model.greedy_action(x), float("nan")
            if self._repeat_left > 0:  # epsilon-z-greedy: keep repeating the random action
                self._repeat_left -= 1
                return self._repeat_action, sig
            if self.rng.random() < self.epsilon(step):
                action = int(self.rng.integers(self.env.n_actions))
                if self.cfg.eps_repeat_mu > 0:  # Dabney et al. (2021): duration n ~ Zipf(mu)
                    self._repeat_left = int(min(self.rng.zipf(self.cfg.eps_repeat_mu), 100_000)) - 1
                    self._repeat_action = action
                return action, sig
            return greedy, sig

    def _update_running(self, sample: TorchSample) -> None:
        """Running means of sigma and of the gap between the two best mean values (ucb_scale)."""
        mean = sample.tensor.mean(dim=sample.sample_axis)[0]  # (A,)
        sigma = float(sigma_of(sample)[0].mean())
        top = mean.topk(min(2, mean.numel())).values
        gap = float(top[0] - top[-1])
        m = self.cfg.ucb_scale_momentum
        if self.sigma_running is None or self.gap_running is None:
            self.sigma_running, self.gap_running = sigma, gap
        else:
            self.sigma_running += m * (sigma - self.sigma_running)
            self.gap_running += m * (gap - self.gap_running)

    def _scaled_ucb(self, sample: TorchSample) -> int:
        """argmax of mean + beta * scale * min(sigma / running mean of sigma, clip).

        ``ucb_scale="sigma"`` uses scale 1 (as the exploration bonus of the glucose wrapper);
        ``"gap"`` uses the running mean gap between the best and second best action, so beta = 1
        means: an action of typical uncertainty is worth one typical gap.
        """
        cfg = self.cfg
        mean = sample.tensor.mean(dim=sample.sample_axis)[0]  # (A,)
        rel = (sigma_of(sample)[0] / max(self.sigma_running or 0.0, 1e-12)).clamp(max=cfg.ucb_scale_clip)
        scale = 1.0 if cfg.ucb_scale == "sigma" else (self.gap_running or 0.0)
        return int((mean + self.beta_now() * scale * rel).argmax())

    # ------------------------------------------------------------------ bandit over the exploration strength
    def beta_now(self) -> float:
        """beta of the current episode: the bandit's arm, or ``config.beta`` without a bandit."""
        return self._arms[self._arm] if self._arms else self.cfg.beta

    def _choose_arm(self) -> int:
        """UCB over the arms of ``beta_arms`` on recent episode returns (as the meta-controller of Agent57).

        Untried arms first. Returns are put in units of their standard deviation over all arms, so
        ``bandit_c`` does not depend on the reward scale of the environment.
        """
        counts = [len(d) for d in self._arm_returns]
        if min(counts) == 0:
            return counts.index(0)
        scale = max(float(np.std(np.concatenate([np.asarray(d) for d in self._arm_returns]))), 1e-8)
        total = sum(counts)
        scores = [float(np.mean(d)) / scale + self.cfg.bandit_c * np.sqrt(np.log(total) / n)
                  for d, n in zip(self._arm_returns, counts, strict=True)]
        return int(np.argmax(scores))

    # ------------------------------------------------------------------ safety fallback
    def _chosen_sigma(self, obs: np.ndarray, action: int) -> float:
        with torch.no_grad():
            return float(sigma_of(self.model.sample(self._tensor(obs)))[0, action])

    def _fallback_takes_over(self, obs: np.ndarray, action: int, learning: bool) -> bool:
        """Whether the safety controller acts instead of ``action``.

        ``fallback_rule="sigma"``: sigma of the chosen action is above the ``fallback_quantile`` of the last
        ``fallback_window`` sigmas seen in training (the threshold is frozen for evaluation). ``"random"``:
        with probability 1 - ``fallback_quantile``, as a control with the same rate but no information.
        """
        cfg = self.cfg
        if cfg.fallback_rule == "random":
            rng = self.rng if learning else self._fb_rng
            return bool(rng.random() < 1.0 - cfg.fallback_quantile)
        s = self._chosen_sigma(obs, action)
        if learning:
            self._fb_sigmas.append(s)
            if len(self._fb_sigmas) >= 100:
                self._fb_threshold = float(np.quantile(self._fb_sigmas, cfg.fallback_quantile))
        return s > self._fb_threshold

    # ------------------------------------------------------------------ learning
    def bonus_now(self) -> float:
        """Current kappa of the optimistic target: falls linearly from ``target_bonus`` to 0.

        The agent learns the optimistic values Q+ and also evaluates greedily on them; letting kappa
        reach 0 lets Q settle back to the real values by the end of the decay.
        """
        cfg = self.cfg
        if cfg.target_bonus <= 0:
            return 0.0
        frac = min(1.0, self.steps_done / max(1, cfg.target_bonus_decay * cfg.total_steps))
        return cfg.target_bonus * (1.0 - frac)

    def _train_step(self) -> None:
        cfg = self.cfg
        if isinstance(self.buffer, PrioritizedReplayBuffer):
            frac = min(1.0, self.steps_done / max(1, cfg.total_steps))
            beta = cfg.per_beta + frac * (1.0 - cfg.per_beta)  # importance sampling: rises to 1
            raw, idx, w = self.buffer.sample_prioritized(cfg.batch_size, self.rng, beta)
            batch = tuple(t.to(self.device) for t in raw)
            loss = self.model.loss(batch, self.target, cfg, bonus=self.bonus_now(), weights=w.to(self.device))
            self.buffer.update_priorities(idx, self.model.last_priority)
        else:
            batch = tuple(t.to(self.device) for t in self.buffer.sample(cfg.batch_size, self.rng))
            loss = self.model.loss(batch, self.target, cfg, bonus=self.bonus_now())
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

    def evaluate(self) -> float:
        """Mean greedy return over ``eval_episodes`` episodes of the evaluation environment."""
        returns = []
        use_fallback = self.fallback is not None and self.cfg.fallback_eval
        steps = taken = 0
        self.model.train(False)  # noisy layers: evaluate with the mean weights
        for i in range(self.cfg.eval_episodes):
            obs, total = self.eval_env.reset(10_000 + i), 0.0
            for _ in range(self.eval_env.max_episode_steps):
                with torch.no_grad():
                    a = self.model.greedy_action(self._tensor(obs))
                if use_fallback and self._fallback_takes_over(obs, a, learning=False):
                    a, taken = int(self.fallback(obs)), taken + 1
                steps += 1
                obs, r, term, trunc = self.eval_env.step(a)
                total += r
                if term or trunc:
                    break
            returns.append(total)
        self.model.train(True)
        if use_fallback:
            self.result.fallback_eval_rate.append(taken / max(1, steps))
        return float(np.mean(returns))

    def _start_episodes(self) -> dict[str, Any]:
        base = self.seed * 100_000 if self.seed is not None else int(self.rng.integers(2**31 - 100_000))
        obs = self.env.reset(base)
        member = int(self.rng.integers(self.model.num_members))
        return {
            "base": base,
            "episode": 0,
            "obs": obs,
            "member": member,
            "return": 0.0,
            "sigmas": [],
            "pending": deque(),  # transitions waiting for their n-step return
            "start_step": self.steps_done,
        }

    def _flush_one(self, pending: deque, last_obs: np.ndarray, term: bool) -> None:
        """Write the oldest pending transition with its (up to) n-step return into the buffer."""
        m = len(pending)
        ret = sum(self.cfg.gamma**i * p[2] for i, p in enumerate(pending)) if m > 1 else pending[0][2]
        s0, a0, _, mask0 = pending.popleft()
        self.buffer.add(s0, a0, ret, last_obs, float(term), mask0, self.cfg.gamma**m)

    def learn(self, steps: int | None = None) -> RunResult:
        """Train and return the recorded curves (cumulative over all calls).

        Args:
            steps: Environment steps to train in this call. Default: what is left of
                ``config.total_steps``. Further calls continue where the last one stopped; the
                epsilon and switch schedules refer to ``config.total_steps``.

        Raises:
            RuntimeError: If ``steps`` is None and the budget is already used up.
        """
        cfg, env, rng, k, result = self.cfg, self.env, self.rng, self.model.num_members, self.result
        if steps is None:
            steps = cfg.total_steps - self.steps_done
            if steps <= 0:
                msg = f"The budget of {cfg.total_steps} steps is used up. Pass learn(steps=...) to train further."
                raise RuntimeError(msg)
        if self._episode is None:
            self._episode = self._start_episodes()
        ep = self._episode
        eval_every = max(1, cfg.total_steps // cfg.eval_points)
        first, last = self.steps_done + 1, self.steps_done + steps

        start = time.perf_counter()
        for step in range(first, last + 1):
            action, sig = self._act(ep["obs"], step, ep["member"])
            if (self.fallback is not None and step >= cfg.learning_starts
                    and self._fallback_takes_over(ep["obs"], action, learning=True)):
                action = int(self.fallback(ep["obs"]))
                result.fallback_steps += 1
            ep["sigmas"].append(sig)
            obs2, r, term, trunc = env.step(action)
            ep["pending"].append((ep["obs"], action, r, self.model.make_mask(rng)))  # mask every step, as before
            if term or trunc:  # end of episode: remaining transitions get shorter returns
                while ep["pending"]:
                    self._flush_one(ep["pending"], obs2, term)
            else:  # after n_step_end only one-step returns; transitions still waiting get shorter ones
                n_now = cfg.n_step if step <= self.n_step_end else 1
                while len(ep["pending"]) >= n_now:
                    self._flush_one(ep["pending"], obs2, term)
            ep["return"] += r
            ep["obs"] = obs2

            if step >= cfg.learning_starts and step % cfg.train_every == 0 and self.buffer.size >= cfg.batch_size:
                for _ in range(cfg.updates_per_step):
                    self._train_step()
            if step % cfg.target_update_steps == 0:
                self.target.load_from(self.model)

            if term or trunc:
                result.episode_returns.append(ep["return"])
                result.episode_ends.append(step)
                ep["episode"] += 1
                ep["obs"] = env.reset(ep["base"] + ep["episode"])
                ep["member"] = int(rng.integers(k))  # Thompson: new member per episode
                if self._arms:  # bandit: credit the arm with the return of an episode played after the switch
                    if ep["start_step"] >= self.switch_step:
                        self._arm_returns[self._arm].append(ep["return"])
                    self._arm = self._choose_arm()
                    result.bandit_choices.append(self._arm)
                ep["start_step"] = step
                self._repeat_left = 0  # epsilon-z-greedy: a repeat ends with the episode
                ep["return"] = 0.0

            if step % eval_every == 0 or step == last:
                sigmas = ep["sigmas"]
                result.eval_steps.append(step)
                result.eval_returns.append(self.evaluate())
                result.sigma_steps.append(step)
                result.sigma_mean.append(float(np.nanmean(sigmas)) if sigmas and k > 1 else float("nan"))
                ep["sigmas"] = []
            self.steps_done = step

        result.total_steps = self.steps_done
        result.seconds += time.perf_counter() - start
        return result

    # ------------------------------------------------------------------ saving
    def save(self, path: str | Path) -> None:
        """Save weights, optimizer state, config and settings. The replay buffer is not saved."""
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "model": self.model.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": asdict(self.cfg),
                "settings": self._settings,
                "steps_done": self.steps_done,
                "ucb_running": [self.sigma_running, self.gap_running],
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: Env | Any,  # noqa: ANN401
        **overrides: Any,  # noqa: ANN401
    ) -> UncertaintyDQN:
        """Rebuild an agent saved with :meth:`save` and load its weights.

        A custom network, adapter instance or exploration function cannot be stored; pass the
        same ``net=``, ``uncertainty=`` or ``explore=`` again in ``overrides``. Other keyword
        arguments of the constructor (``eval_env``, ``device``, ...) can be given as well.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != CHECKPOINT_FORMAT:
            msg = f"Unknown checkpoint format {ckpt.get('format')!r} in {path}."
            raise ValueError(msg)
        settings = {k: v for k, v in ckpt["settings"].items() if v is not None}
        if "uncertainty" not in settings and "uncertainty" not in overrides:
            msg = "The checkpoint used an adapter instance; pass uncertainty=... to load it."
            raise ValueError(msg)
        if "explore" not in settings and "explore" not in overrides:
            msg = "The checkpoint used an exploration function; pass explore=... to load it."
            raise ValueError(msg)
        kwargs = {**settings, **overrides, "config": AgentConfig(**ckpt["config"])}
        agent = cls(env, **kwargs)
        agent.model.load_state_dict(ckpt["model"])
        agent.target.load_state_dict(ckpt["target"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        agent.steps_done = ckpt["steps_done"]
        agent.sigma_running, agent.gap_running = ckpt.get("ucb_running", [None, None])  # older checkpoints: none
        return agent
