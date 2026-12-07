"""Choose settings for a new environment automatically (stage 1: a quick look, no training).

A few episodes with random actions measure the size of the observation, the number of actions, the episode
length and how often and how strongly rewards come. Simple rules turn this into an :class:`AgentConfig` on top
of :meth:`AgentConfig.standard`. Every choice comes with a reason, so it is clear why a value was set::

    from probly_rl import UncertaintyDQN, auto

    cfg = auto.config(env, total_steps=100_000, verbose=True)
    agent = UncertaintyDQN(env, config=cfg)

The rules follow what the experiments in ``deepsea_rl/docs/versuche`` measured (T15, T54, T56). They are a
starting point, not a search: stage 2 (a quick search over a few candidates) follows once the experiments
on larger default networks (T59) and the exploration bandit (T58) are evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from probly_rl.config import AgentConfig
from probly_rl.env import as_env


@dataclass
class EnvProfile:
    """What a few episodes with random actions show about an environment."""

    name: str
    obs_dim: int
    n_actions: int
    max_episode_steps: int
    episodes: int
    steps: int
    episode_length: float  # mean over the probe episodes
    return_mean: float
    return_std: float
    big_reward_rate: float  # share of steps with a large reward (above the middle between median and maximum)
    reward_abs_max: float

    @property
    def sparse(self) -> bool:
        """Exploration is hard: random play (almost) always gets the same return, or large rewards are rare.

        Random play with the same return every time (MountainCar, Acrobot, Deep Sea, FrozenLake) has not found
        what the task is about. Otherwise rewards count as rare when fewer than 2 % of the steps bring a reward
        clearly above the usual one. A constant reward per step (CartPole) is not rare.
        """
        same_return = self.return_std < 0.05 * max(1.0, abs(self.return_mean))
        return same_return or 0.0 < self.big_reward_rate < 0.02


def probe(env: Any, episodes: int = 10, max_steps: int = 5_000, seed: int = 0) -> EnvProfile:  # noqa: ANN401
    """Play up to ``episodes`` episodes (at most ``max_steps`` steps) with random actions and measure them."""
    e = as_env(env)
    rng = np.random.default_rng(seed)
    returns, lengths, rewards = [], [], []
    steps = 0
    for i in range(episodes):
        e.reset(seed + i)
        total, n = 0.0, 0
        for _ in range(e.max_episode_steps):
            _, r, term, trunc = e.step(int(rng.integers(e.n_actions)))
            total, n = total + r, n + 1
            rewards.append(r)
            if term or trunc or steps + n >= max_steps:
                break
        returns.append(total)
        lengths.append(n)
        steps += n
        if steps >= max_steps:
            break
    r = np.asarray(rewards, dtype=np.float64)
    median, top = (float(np.median(r)), float(r.max())) if r.size else (0.0, 0.0)
    big = r > median + 0.5 * (top - median) if top > median else np.zeros_like(r, dtype=bool)  # no reward above usual
    return EnvProfile(
        name=getattr(e, "name", type(e).__name__),
        obs_dim=e.obs_dim,
        n_actions=e.n_actions,
        max_episode_steps=e.max_episode_steps,
        episodes=len(returns),
        steps=steps,
        episode_length=float(np.mean(lengths)),
        return_mean=float(np.mean(returns)),
        return_std=float(np.std(returns)),
        big_reward_rate=float(np.mean(big)) if r.size else 0.0,
        reward_abs_max=float(np.abs(r).max()) if r.size else 0.0,
    )


@dataclass
class Choice:
    """The chosen settings with one reason each, and warnings worth reading."""

    settings: dict[str, Any] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def set(self, key: str, value: Any, reason: str) -> None:  # noqa: ANN401
        """Record ``key = value`` with its reason."""
        self.settings[key], self.reasons[key] = value, reason


def choose(profile: EnvProfile, total_steps: int) -> Choice:
    """Settings for ``total_steps`` steps in an environment described by ``profile``."""
    c = Choice()
    large = total_steps >= 30_000 or profile.obs_dim > 64
    if large:
        c.set("hidden", 256, "larger task or budget: two layers of 256 as in the rl-baselines3-zoo (stronger in T54)")
        c.set("layers", 2, "see hidden")
        c.set("batch_size", 128, "with the larger network, as in the rl-baselines3-zoo")
        c.set("train_every", 4, "train every 4 steps with 4 updates: same updates per step, less overhead")
        c.set("updates_per_step", 4, "see train_every")
        c.set("lr", 6.3e-4, "rl-baselines3-zoo value for networks of this size")
    else:
        c.set("hidden", 128, "small task and budget: one layer of 128 is enough and fast")
        c.set("layers", 1, "see hidden")
    c.set("target_update_steps", 250 if total_steps >= 20_000 else 100,
          "copy the target network often enough to see many copies within the budget")
    c.set("learning_starts", int(min(1_000, max(64, total_steps // 50))), "about 2 % of the budget before learning")
    c.set("buffer_size", int(min(100_000, total_steps)), "the whole run fits into the replay buffer")
    if profile.sparse:
        frac, why = 0.3, "rare rewards: a longer epsilon phase finds the first rewards before UCB takes over (T4, T15)"
    else:
        frac, why = 0.15, "frequent rewards: a short epsilon phase leaves more budget for directed exploration (T15)"
    c.set("eps_decay_frac", frac, why)
    c.set("switch_frac", frac, "switch to UCB when epsilon has decayed")
    noisy = abs(profile.return_mean) > 0 and profile.return_std > abs(profile.return_mean)
    c.set("eval_episodes", 5 if noisy else 3, "random returns vary a lot: average more evaluation episodes"
          if noisy else "returns are steady enough for 3 evaluation episodes")
    c.set("total_steps", int(total_steps), "your budget")

    episodes = total_steps / max(1.0, profile.episode_length)
    if episodes < 30:
        c.warnings.append(f"the budget covers only about {episodes:.0f} episodes of random play; DQN usually needs "
                          "far more. Consider a larger total_steps.")
    if profile.reward_abs_max > 100:
        c.warnings.append(f"single rewards reach {profile.reward_abs_max:.0f}; if learning is unstable, scale the "
                          "rewards down (e.g. a gymnasium.wrappers.TransformReward).")
    if profile.sparse:
        c.warnings.append("random play rarely meets a reward clearly better than usual: exploration is the hard part "
                          "here, which is where probly helps most (Deep Sea, T12).")
    c.warnings.append("if mistakes while exploring are costly (crashes, unsafe states), reduce beta or compare "
                      "with num_members=1; a known controller via fallback=... with fallback_eval=True helped at "
                      "test time, but taking over during training hurt the standard (LunarLander, T56, T57).")
    return c


def config(env: Any, total_steps: int, *, verbose: bool = False, seed: int = 0, **overrides: Any) -> AgentConfig:  # noqa: ANN401
    """Recommended :class:`AgentConfig` for ``env`` and ``total_steps``: the standard plus measured choices.

    ``overrides`` win over the automatic choices. With ``verbose`` the measurements, every choice with its
    reason and the warnings are printed.
    """
    profile = probe(env, seed=seed)
    choice = choose(profile, total_steps)
    if verbose:
        print(describe(profile, choice))
    return AgentConfig.standard(**{**choice.settings, **overrides})


def describe(profile: EnvProfile, choice: Choice) -> str:
    """Readable summary of the measurements and the choices."""
    lines = [
        f"probly_rl.auto: {profile.name}",
        f"  measured with {profile.episodes} random episodes ({profile.steps} steps): observation {profile.obs_dim}, "
        f"{profile.n_actions} actions, episode length {profile.episode_length:.0f}, "
        f"return {profile.return_mean:.2f} +- {profile.return_std:.2f}, large rewards in "
        f"{100 * profile.big_reward_rate:.1f} % of the steps ({'sparse' if profile.sparse else 'dense'})",
        "  chosen (on top of AgentConfig.standard()):",
    ]
    lines += [f"    {k} = {v}: {choice.reasons[k]}" for k, v in choice.settings.items()]
    lines += [f"  note: {w}" for w in choice.warnings]
    return "\n".join(lines)
