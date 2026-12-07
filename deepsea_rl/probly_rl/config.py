"""Settings and results of a training run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Self

STANDARD_SETTINGS: dict[str, Any] = {
    "dueling": True,
    "per_alpha": 0.6,
    "per_sigma": 0.0,
    "directed": "thompson_ucb",
    "eps_repeat_mu": 2.0,
}
"""What :meth:`AgentConfig.standard` changes on top of the defaults.

Dueling network, prioritized replay by TD error only, Thompson sampling with a UCB bonus after the
epsilon phase and epsilon-z-greedy with mu = 2. Chosen on a test series of six environments, where it
beat the defaults (ensemble with prior, epsilon-greedy then UCB) by +0.11 normalized IQM over 60 seeds
without hurting any environment.
"""


@dataclass
class AgentConfig:
    """All hyperparameters of :class:`~probly_rl.UncertaintyDQN`.

    The defaults are reasonable for small control tasks. Exploration-specific settings only
    matter for the matching ``explore`` mode, adapter-specific ones only for that adapter.
    """

    total_steps: int = 10_000
    num_members: int = 5  # K: ensemble members, or Monte Carlo samples for dropout
    mask_prob: float = 0.5  # ensemble: probability that a member learns from a transition
    beta: float = 2.0  # UCB weight of sigma
    ucb_scale: str = "none"  # UCB bonus: "none" beta*sigma, "sigma" beta*s, "gap" beta*gap*s, s = min(sigma/mean, clip)
    ucb_scale_clip: float = 3.0  # upper bound of sigma relative to its running mean
    ucb_scale_momentum: float = 0.001  # weight of the newest state in the running means (about 1/steps)
    directed: str = "ucb"  # rule of explore="ucb" and after the switch: "ucb", "ids" or "thompson_ucb"
    ids_lambda: float = 0.1  # directed="ids": width of the confidence intervals in units of sigma
    eps_repeat_mu: float = 0.0  # epsilon-z-greedy: repeat a random action for n ~ Zipf(mu) steps, 0 = off
    target_pessimism: float = 0.0  # alpha: learning target r + gamma * (Q(s') - alpha * sigma(s')), 0 = off
    dueling: bool = False  # default network: separate value and advantage streams
    noisy: bool = False  # default network: noisy linear layers (NoisyNets), noise is off during evaluation
    per_alpha: float = 0.0  # prioritized replay: priority**alpha, 0 = uniform replay
    per_sigma: float = 1.0  # prioritized replay: priority = |TD error| + per_sigma * sigma(s, a)
    per_beta: float = 0.4  # prioritized replay: importance-sampling exponent, rises linearly to 1
    prior_scale: float = 3.0  # ensemble: weight of the fixed random prior network, 0 = off
    switch_frac: float = 0.3  # explore="switch": fraction of the budget with epsilon-greedy
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.3
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 100_000
    hidden: int = 128  # default network only
    layers: int = 1  # default network only
    target_update_steps: int = 500
    train_every: int = 1
    updates_per_step: int = 1  # updates per training step; >1 = more compute, same experience
    learning_starts: int = 64
    double_dqn: bool = True
    bootstrap_action: str = "own"  # ensemble, double DQN: "own" every member picks its next action, "mean" the mean does
    fallback_controller: str = ""  # name of a safety controller the caller resolves (e.g. "lunar_heuristic"), "" = off
    fallback_quantile: float = 0.9  # fallback acts when sigma of the chosen action is above this quantile of recent sigmas
    fallback_rule: str = "sigma"  # "sigma", or "random": same rate, ignoring sigma (control)
    fallback_window: int = 5000  # recent sigmas the quantile is taken over
    fallback_eval: bool = False  # also hand uncertain steps of the greedy evaluation to the controller
    beta_arms: str = ""  # bandit over beta per episode after the switch, "0,0.5,2" or "0/0.5/2" (0 = follow the mean)
    bandit_c: float = 1.0  # exploration weight of the bandit's UCB over arms (returns in units of their std)
    bandit_window: int = 100  # most recent episode returns per arm the bandit remembers
    grad_clip: float = 10.0
    weighted_backup: float = 0.0  # ensemble: SUNRISE temperature T, 0 = off
    target_bonus: float = 0.0  # kappa: weight of sigma(s, a) in the learning target, 0 = off
    target_bonus_clip: float = 1.0  # upper bound for kappa * sigma per step
    target_bonus_decay: float = 1.0  # fraction of the budget over which kappa falls linearly to 0
    n_step: int = 1  # steps per return, 1 = one-step targets
    n_step_frac: float = 1.0  # fraction of the budget with n-step returns, afterwards one-step
    train_backbone: bool = False  # subensemble: shared backbone learns along (probly freezes it)
    dropout_p: float = 0.1  # dropout: drop probability of the inserted dropout layers
    mc_samples: int = 30  # dropout: Monte Carlo forward passes per sample (cheap, they are batched)
    eval_points: int = 10
    eval_episodes: int = 3

    @classmethod
    def standard(cls, **overrides: Any) -> Self:  # noqa: ANN401
        """The recommended setting: the defaults plus :data:`STANDARD_SETTINGS`.

        Use it with the agent's defaults ``uncertainty="ensemble"`` and ``explore="switch"`` and keep
        the prior (``prior_scale > 0``)::

            agent = UncertaintyDQN(env, config=AgentConfig.standard(total_steps=50_000))

        Args:
            **overrides: Further settings, applied after the standard ones.

        Returns:
            The configuration.
        """
        return cls(**{**STANDARD_SETTINGS, **overrides})


@dataclass
class RunResult:
    """What :meth:`~probly_rl.UncertaintyDQN.learn` records."""

    env: str
    variant: str
    seed: int | None
    total_steps: int
    eval_steps: list[int] = field(default_factory=list)
    eval_returns: list[float] = field(default_factory=list)  # mean over eval_episodes, greedy
    episode_returns: list[float] = field(default_factory=list)  # training episodes
    episode_ends: list[int] = field(default_factory=list)  # step at which each episode ended
    sigma_steps: list[int] = field(default_factory=list)
    sigma_mean: list[float] = field(default_factory=list)  # mean sigma of the visited states
    seconds: float = 0.0
    config: dict = field(default_factory=dict)
    fallback_steps: int = 0  # training steps the safety controller acted
    fallback_eval_rate: list[float] = field(default_factory=list)  # share of evaluation steps it acted, per eval point
    bandit_choices: list[int] = field(default_factory=list)  # arm (index into beta_arms) chosen for each episode

    @property
    def final_eval(self) -> float:
        """Greedy return at the last evaluation point."""
        return self.eval_returns[-1] if self.eval_returns else float("nan")

    def to_dict(self) -> dict:
        """Plain dict, e.g. for JSON."""
        return asdict(self)
