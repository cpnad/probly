"""The agent ("uncertainty agent"): every part of the model and its training, in one file.

Parts (see PROGRESS.txt for what each one is for):
  1. Config                     all settings, with the reason for each
  2. Networks                   Torso (DQN conv torso + LayerNorm), HeadedNet (shared torso,
                                several linear heads), QEnsemble (score heads + fixed random
                                priors = a sub-ensemble), Head (linear head on a shared torso)
  3. Learning targets           lambda_returns (Q(lambda)), bootstrap_values (next-state value,
                                incl. --double_q 2)
  4. Curiosity                  bonus from head disagreement and/or Model 3 (predicted error of
                                the score network), learned by its own curiosity Q-network
  5. Memories                   prioritised sequence replay, reward memory (fifo or mixed:
                                most points + rarest rewards)
  6. Update (make_update)       one PQN-style update: play NUM_ENVS games x NUM_STEPS steps,
                                then epochs x minibatches of gradient steps on new + replayed moves
  7. Training loop (train)      tests at checkpoints, logs, pause/resume snapshots, stop at a
                                target score
Run:
    python model.py --game pong --bonus both --num_heads 8 ... --name my_run --seeds 0
(the scripts in scripts/ hold the exact commands used for each game).
"""

import argparse
import csv
import json
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from envs import NUM_ACTIONS, desync, make_env, vreset, vstep



# ==============================================================================
# 1. Config
# ==============================================================================

# Where runs are kept: uncertainty_agent/runs, or UA_RUNS_DIR if set (e.g. a Google
# Drive folder on Colab, so snapshots and checkpoints survive a disconnect)
RUNS_DIR = Path(os.environ.get("UA_RUNS_DIR", Path(__file__).parent / "runs"))

@dataclass
class Config:
    name: str = "pong_ucb"
    game: str = "pong"
    seed: int = 0
    # How actions are chosen during training: eps | switch | ucb | thompson
    # (intrinsic: see train_intrinsic.py)
    explore: str = "ucb"

    total_steps: int = 10_000_000  # agent steps; each one is 4 game frames
    num_envs: int = 1024
    num_steps: int = 8
    num_minibatches: int = 32
    num_epochs: int = 2
    lr: float = 2.5e-4
    max_grad_norm: float = 10.0
    # The learning rate stays at lr until lr_decay_start (fraction of training),
    # then falls linearly to lr * lr_final at the end. 1.0 = no decay.
    lr_decay_start: float = 0.0
    lr_final: float = 1.0
    gamma: float = 0.99
    lam: float = 0.65

    num_heads: int = 8
    prior_scale: float = 0.5  # 0 disables the fixed random priors
    mask_prob: float = 0.5  # chance that a head trains on a given transition
    double_q: int = 1  # 1: one head picks the next action, another scores it; 2: the heads' mean picks, each head scores it

    # eps:    epsilon falls 1 -> eps_final over the first explore_frac of training
    # switch: most uncertain action for explore_frac of training, then greedy
    # ucb:    beta falls beta_start -> 0 over the first explore_frac of training
    explore_frac: float = 0.3
    beta_start: float = 2.0
    eps_final: float = 0.01  # small random-action rate, the same for every mode

    sticky_actions: float = 0.25

    # Curiosity bonus (train_intrinsic.py): none | disagree | rnd | error | both.
    # The bonus is learned by its own value network; test games never use it.
    # both = disagreement (unfamiliar screens) + Model 3's predicted error, each
    # normalised on its own, then averaged.
    bonus: str = "none"
    # shared = 1: the curiosity network and Model 3 become single linear heads on
    # the score network's torso (one backbone, a sub-ensemble of score heads plus a
    # curiosity head and an error head). Curiosity also trains the torso; Model 3
    # only reads it (stop-gradient), so it can't shape the features it judges.
    shared: int = 0
    bonus_coef: float = 1.0
    gamma_int: float = 0.99
    int_scale: float = 1.0  # multiplies the curiosity reward
    # bonus_decay > 0: the bonus strength falls to 0 by that fraction of training,
    # starting from bonus_fade_start (a fraction too; 0 = fade from the start)
    # bonus_mixed = 1: a quarter of the games act with no bonus, and the others
    # with strengths spread evenly from 0.1 to 1 times bonus_coef
    bonus_decay: float = 0.0
    bonus_fade_start: float = 0.0
    bonus_mixed: int = 0
    # survival_bonus > 0 (as in NGU/Agent57): the normalised curiosity reward
    # (centred, clipped to [-1, 3]) is shifted up by this amount, and stops when a
    # life or game ends. Staying alive then keeps earning curiosity, and dying
    # costs it. 1 makes it never negative; 0.25 makes survival worth a quarter as
    # much. 0 (default, all runs before 2026-11-29): centred on 0 and continues
    # across ends.
    survival_bonus: float = 0.0

    # The three Agent57 parts below (added 2026-11-30) are all off by default, so
    # earlier runs and their pause snapshots are unchanged. They apply to every
    # game with the same settings.
    #
    # Longer horizon (R2D2 / Agent57): with value_rescale = 1 the score network
    # learns h(Q) instead of Q, where h(x) = sign(x)(sqrt(|x| + 1) - 1) + 0.001 x,
    # so values stay small when gamma is close to 1. Used with --gamma 0.997
    # (R2D2's discount; 0.99 counts a reward 300 steps away 20 times less).
    value_rescale: int = 0
    # Episodic curiosity (NGU): episodic = 1 multiplies the lifelong bonus
    # (bonus above) into NGU's per-game novelty. Each game keeps a memory of
    # embeddings of the screens it has seen (episodic_slots per game, oldest
    # overwritten); a screen is rewarded by how far it is from its
    # episodic_k nearest neighbours there. The embedding is trained to tell which
    # action led from one screen to the next, so it ignores what the agent can't
    # affect. Reward = episodic novelty * clip(1 + normalised lifelong bonus, 1, 5),
    # then normalised like the other bonuses. Curiosity then stops at the end of a
    # game, and the step into a new game earns none (fixed 2026-11-30: before,
    # the fresh memory of a new game made dying attractive).
    episodic: int = 0
    episodic_slots: int = 1024
    episodic_k: int = 10
    # Prioritised replay (R2D2): replay = 1 keeps the last replay_steps steps of
    # every game (frames stored once; 1024 games x 128 = 131k transitions) and each
    # update also learns from replayed 8-step sequences, replay_ratio of them per
    # new transition. Sequences are drawn in proportion to priority ** replay_alpha,
    # where priority = 0.9 max + 0.1 mean of the score network's errors on them;
    # importance weights (exponent replay_beta, rising to 1 by the end) correct for
    # the uneven drawing. Only the score network learns from replay.
    replay: int = 0
    replay_steps: int = 128
    replay_ratio: float = 0.5
    # reward_memory > 0 (needs replay): a separate memory of that many slots keeps
    # every stretch of play with a reward (any non-zero one): the rollout (num_steps steps) with
    # the reward plus the two rollouts before it, with frame history. Only newer
    # rewarded stretches overwrite it, so rare rewards are not pushed out of the
    # main replay memory. reward_memory_share of the replayed sequences are drawn
    # from it (uniformly, full weight). 0 = off (all runs before 2026-12-02).
    reward_memory: int = 0
    reward_memory_share: float = 0.25
    # steps kept before the rewarded rollout; 0 = two rollouts (2 x num_steps, as
    # before). Set it (e.g. 256) when num_steps is short, so a stretch still holds
    # the way to the reward: with 128 games x 8 steps, 2 x num_steps is only 16.
    reward_memory_lead: int = 0
    # Which stretches the reward memory keeps when it is full:
    #   fifo:  the newest (the oldest stretch is overwritten; all runs before 2026-12-05)
    #   mixed: half the slots keep the stretches with the most points (the game's
    #          own, unclipped score change during the rewarded rollout; equal points:
    #          the oldest goes), the other half the rarest kinds of reward (how often
    #          that score change has been seen so far; equal: the oldest goes). Every
    #          new stretch is offered to both halves; sampling stays uniform over all
    #          filled slots. The raw score only decides what is kept: the learning
    #          target stays clipped.
    reward_memory_keep: str = "fifo"
    replay_alpha: float = 0.6
    replay_beta: float = 0.4
    # trace_cut = 1: the score network's Q(lambda) targets stop following the
    # played-out return at the first action that wasn't the score network's own
    # greedy choice (Watkins' Q(lambda); Agent57/R2D2 use Retrace for the same
    # reason). Without it (0, all runs before 2026-11-30) the score network learns
    # the value of play steered by curiosity, which the test player can't follow.
    trace_cut: int = 0

    # Saved along the way: checkpoints/ (weights) and trajectory.csv (greedy test
    # games on the mean over heads, with no exploration)
    num_checkpoints: int = 20
    eval_envs: int = 64
    eval_steps: int = 2500
    # stop_at_target = 1: training ends (weights saved, DONE written) at the first
    # checkpoint test whose average points per game (unfinished games counted with
    # their points so far) reach target_score, e.g. the human score of the game
    stop_at_target: int = 0
    target_score: float = 0.0
    # 1: training only saves checkpoints; checkpoint_tester.py tests them on the
    # CPU at the same time and writes trajectory.csv (same games, same rule)
    test_on_cpu: int = 0
    # 1: the original Atari game (ALE, ale-py's ROMs; see ale_env.py) instead of
    # JAXtari's version. One seed per run.
    ale: int = 0

    # Speed options (0/1). native_downscale renders the game directly at 84x84;
    # half_precision runs the network in bfloat16.
    native_downscale: int = 1
    color: int = 0  # 1: colour screens (3 channels) instead of grayscale
    # > 0: before training, each game plays up to this many random steps, so the
    # games do not all start, and end, at the same moment
    desync_steps: int = 0
    half_precision: int = 0


# ==============================================================================
# 2. Networks
# ==============================================================================

class Torso(nn.Module):
    channels: tuple = (32, 64, 64)
    hidden: int = 512
    dtype: type = jnp.float32

    @nn.compact
    def __call__(self, obs):
        # (batch, frames, 84, 84, channels) uint8 -> (batch, 84, 84, frames * channels)
        # in [0, 1]. With 1 channel this is the same input as before colour existed.
        x = jnp.transpose(obs, (0, 2, 3, 1, 4))
        x = x.reshape(*x.shape[:3], -1).astype(self.dtype) / 255.0
        for ch, kernel, stride in zip(self.channels, (8, 4, 3), (4, 2, 1)):
            x = nn.Conv(
                ch,
                (kernel, kernel),
                (stride, stride),
                padding="VALID",
                kernel_init=nn.initializers.he_normal(),
                dtype=self.dtype,
            )(x)
            x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        x = x.reshape(x.shape[0], -1)
        x = nn.Dense(
            self.hidden, kernel_init=nn.initializers.he_normal(), dtype=self.dtype
        )(x)
        return nn.relu(nn.LayerNorm(dtype=self.dtype)(x))

class HeadedNet(nn.Module):
    """Shared torso with independently initialised linear heads: (heads, batch, actions)."""

    num_heads: int
    channels: tuple = (32, 64, 64)
    hidden: int = 512
    dtype: type = jnp.float32
    zero_heads: bool = False  # start every output at exactly 0

    @nn.compact
    def __call__(self, obs, features_only=False):
        # heads stay in float32 so small disagreements are not rounded away
        h = Torso(self.channels, self.hidden, self.dtype)(obs).astype(jnp.float32)
        if features_only:  # the torso's output, for heads that share it
            return h
        heads = nn.vmap(
            nn.Dense,
            in_axes=None,
            out_axes=0,
            axis_size=self.num_heads,
            variable_axes={"params": 0},
            split_rngs={"params": True},
        )
        init = (
            nn.initializers.zeros if self.zero_heads
            else nn.initializers.lecun_normal()
        )
        return heads(NUM_ACTIONS, kernel_init=init)(h)

class QEnsemble:
    """Trainable multi-head Q-network plus a fixed random prior for each head.

    The priors are never trained. Where the network has seen data it learns to
    cancel them out; elsewhere they keep the heads apart, even without rewards.
    """

    def __init__(self, cfg: Config):
        dtype = jnp.bfloat16 if cfg.half_precision else jnp.float32
        self.net = HeadedNet(cfg.num_heads, dtype=dtype)
        self.prior = HeadedNet(
            cfg.num_heads, channels=(16, 32, 32), hidden=128, dtype=dtype
        )
        self.prior_scale = cfg.prior_scale
        self.channels = 3 if cfg.color else 1

    def init(self, key):
        k_net, k_prior = jax.random.split(key)
        obs = jnp.zeros((1, 4, 84, 84, self.channels), jnp.uint8)
        return self.net.init(k_net, obs), self.prior.init(k_prior, obs)

    def __call__(self, params, prior_params, obs):
        q = self.net.apply(params, obs)
        if self.prior_scale > 0:
            prior = jax.lax.stop_gradient(self.prior.apply(prior_params, obs))
            q = q + self.prior_scale * prior
        return q

    def features(self, params, obs):
        """The trained torso's output (batch, hidden), without the heads or prior."""
        return self.net.apply(params, obs, features_only=True)


class Head(nn.Module):
    """A linear head on the score network's torso features (--shared 1). Returns
    (1, batch, actions), like a one-head HeadedNet."""

    zero: bool = False  # start every output at exactly 0 (the curiosity head)

    @nn.compact
    def __call__(self, h):
        init = nn.initializers.zeros if self.zero else nn.initializers.lecun_normal()
        return nn.Dense(NUM_ACTIONS, kernel_init=init)(h)[None]

class RndNet(nn.Module):
    """Embeds the newest frame only."""

    out: int = 64

    @nn.compact
    def __call__(self, obs):
        h = Torso((16, 32, 32), 128)(obs[:, -1:])
        return nn.Dense(self.out)(h)

class InverseModel(nn.Module):
    """NGU's embedding: trained only to tell which action led from obs to next_obs."""

    dim: int = 32

    def setup(self):
        self.torso = Torso((16, 32, 32), 128)
        self.out = nn.Dense(self.dim)
        self.hidden = nn.Dense(128)
        self.logits = nn.Dense(NUM_ACTIONS)

    def embed(self, obs):
        return self.out(self.torso(obs))

    def __call__(self, obs, next_obs):
        h = jnp.concatenate([self.embed(obs), self.embed(next_obs)], -1)
        return self.logits(nn.relu(self.hidden(h)))


# ==============================================================================
# 3. Learning targets
# ==============================================================================

def rescale(x, eps=1e-3):
    """R2D2's value rescaling h: squashes large values, keeps small ones."""
    return jnp.sign(x) * (jnp.sqrt(jnp.abs(x) + 1.0) - 1.0) + eps * x

def unrescale(x, eps=1e-3):
    """Inverse of rescale."""
    return jnp.sign(x) * (
        jnp.square((jnp.sqrt(1.0 + 4.0 * eps * (jnp.abs(x) + 1.0 + eps)) - 1.0)
                   / (2.0 * eps)) - 1.0
    )

def lambda_returns(rewards, dones, q_next, last_q, gamma, lam, rescaled=False,
                   trace=None):
    """Q(lambda) targets, computed separately for each head.

    rewards, dones: (T, envs); q_next: (T, heads, envs); last_q: (heads, envs)
    rescaled: the Q-values are h(Q) (see rescale); targets are returned as h too.
    trace: (T, envs), 1 where the action taken was the one the network itself
        would take, else 0. The target then follows the played-out return only
        through such actions and stops at the first other one (Watkins' Q(lambda)),
        so the values describe the network's own greedy play, not the exploring
        player's. None (default) follows every action (Peng's Q(lambda)).
    """
    if rescaled:
        targets = lambda_returns(rewards, dones, unrescale(q_next), unrescale(last_q),
                                 gamma, lam, trace=trace)
        return rescale(targets)
    if trace is None:
        trace = jnp.ones_like(rewards)

    def step(carry, x):
        next_return, next_q, next_trace = carry
        reward, done, q, c = x
        # next_return continues with the next action: use it only if that action
        # was the network's own choice
        ret = reward + gamma * (1.0 - done) * (
            next_q + lam * next_trace * (next_return - next_q)
        )
        return (ret, q, c), ret

    _, targets = jax.lax.scan(
        step, (last_q, last_q, jnp.ones_like(rewards[0])),
        (rewards, dones, q_next, trace), reverse=True
    )
    return targets

def bootstrap_values(cfg: Config, q):
    """Value of the next state for each head; q: (heads, envs, actions).

    Taking each head's own maximum overestimates, because the maximum picks out
    noise. With double_q 1, the next head in line picks the action and this head
    scores it, so the two errors are less correlated (this underestimated with 8
    heads: Beam Rider). With double_q 2, the mean of all heads picks the action (the
    test games' rule) and each head scores it: averaging takes most of the noise
    out of the choice, without the pessimism of another head's choice.
    """
    if not cfg.double_q:
        return q.max(-1)
    if cfg.double_q == 2:
        action = jnp.broadcast_to(q.mean(0).argmax(-1), q.shape[:-1])
        return jnp.take_along_axis(q, action[..., None], axis=-1)[..., 0]
    action = jnp.roll(q, -1, axis=0).argmax(-1)
    return jnp.take_along_axis(q, action[..., None], axis=-1)[..., 0]


# ==============================================================================
# 4. Curiosity helpers (NGU episodic novelty, optional)
# ==============================================================================

# NGU's episodic novelty constants (Badia et al. 2020)
KERNEL_EPS = 1e-3  # pseudo-count in the kernel

KERNEL_C = 1e-3  # added to the similarity

def episodic_novelty(e, mem, count, dm2, k):
    """NGU's episodic reward of embeddings e (envs, d) against each game's memory.

    Neighbours that don't exist yet (fewer than k screens remembered) count as
    lying at the typical distance, so the first screens of a game get a large
    but bounded reward instead of 1 / C.
    """
    slots = mem.shape[1]
    # squared distances without an (envs, slots, dim) array
    d2 = jnp.maximum(jnp.square(e).sum(-1)[:, None] + jnp.square(mem).sum(-1)
                     - 2.0 * jnp.einsum("ed,esd->es", e, mem), 0.0)  # (envs, slots)
    valid = jnp.arange(slots)[None] < count[:, None]
    d2 = jnp.where(valid, d2, jnp.inf)
    nn_d2 = -jax.lax.top_k(-d2, k)[0]  # k smallest; inf where missing
    found = jnp.isfinite(nn_d2)
    scale = jnp.maximum(dm2, 1e-8)
    kernel = jnp.where(found, KERNEL_EPS / (nn_d2 / scale + KERNEL_EPS),
                       KERNEL_EPS / (1.0 + KERNEL_EPS))
    reward = 1.0 / (jnp.sqrt(kernel.sum(-1)) + KERNEL_C)
    mean_d2 = jnp.where(found, nn_d2, 0.0).sum() / jnp.maximum(found.sum(), 1)
    return reward, mean_d2, found.any()


# ==============================================================================
# 5. Memories: replay and reward memory
# ==============================================================================

SEQ_ETA = 0.9  # sequence priority = 0.9 max + 0.1 mean (R2D2)

def frame_stacks(frames, first, t, env, blank_start=False):
    """Rebuild the 4-frame observations at ring positions t (any shape) of games env.

    Mirrors the env's frame stacking: the stack shifts by one frame per step. At
    the start of a game JAXtari (PixelObsWrapper) holds 4 copies of the first
    frame; ALE (blank_start) holds 3 black frames and the first frame. first[t]
    marks the first observation of a game.
    """
    size = frames.shape[0]
    f0, f1, f2 = (first[(t - j) % size, env] for j in range(3))
    back_limit = jnp.where(f0, 0, jnp.where(f1, 1, jnp.where(f2, 2, 3)))
    idx = jnp.stack([t - jnp.minimum(3 - s, back_limit) for s in range(4)], -1)
    out = frames[idx % size, env[..., None]]  # (..., 4, H, W, C)
    if blank_start:  # frames from before the game began are black
        before = jnp.stack([3 - s > back_limit for s in range(4)], -1)
        out = jnp.where(before[..., None, None, None], 0, out)
    return out

RARITY_VALUES = 32  # distinct score changes counted for the "rarest" half

def mixed_keep(meta, cand_points, rewarded, now):
    """Mixed reward memory (reward_memory_keep = mixed): which slots this update's
    rewarded stretches go to.

    meta: per slot "points" (raw points of its stretch) and "age" (update it was
    written; -1 = empty), plus "seen_vals" / "seen_cnt", how often each score change
    has been seen. cand_points, rewarded: per game. Slots [0, half) keep the most
    points, [half, slots) the rarest score changes; a new stretch replaces the
    weakest slot of a half if it is at least as good (so among equals the oldest
    goes), and fills empty slots first. Games are offered one after another.
    Returns the new meta and, per game, its slot in each half (slots = none; a slot
    taken again later in the same update belongs to the later game).
    """
    slots = meta["points"].shape[0]
    half = slots // 2
    in_a = jnp.arange(slots) < half
    never = jnp.iinfo(jnp.int32).max

    def count_of(vals, seen_vals, seen_cnt):
        match = (seen_vals[None] == vals[:, None]) & (seen_cnt[None] > 0)
        return (match * seen_cnt[None]).sum(-1)  # never seen: 0, the rarest

    def weakest(part, key, age):
        """The slot of a half to replace: an empty one first, else the one with
        the smallest key (the oldest among equals). Also: any empty, smallest key."""
        empty = (age < 0) & part
        k = jnp.where(part, key, jnp.inf)
        low = jnp.where(part & (k == k.min()), age, never).argmin()
        return jnp.where(empty.any(), empty.argmax(), low), empty.any(), k.min()

    def offer(carry, x):
        points, age, seen_vals, seen_cnt, owner = carry
        g, v, r = x
        # count this score change (a full table leaves new values uncounted: rare)
        known = (seen_vals == v) & (seen_cnt > 0)
        free = seen_cnt == 0
        k = jnp.where(known.any(), known.argmax(), free.argmax())
        add = r & (known.any() | free.any())
        seen_vals = jnp.where(add & ~known.any(), seen_vals.at[k].set(v), seen_vals)
        seen_cnt = jnp.where(add, seen_cnt.at[k].add(1), seen_cnt)
        cnt_v = count_of(v[None], seen_vals, seen_cnt)[0].astype(jnp.float32)
        # highest half: the fewest points go first
        t_a, empty_a, low_a = weakest(in_a, points, age)
        put_a = r & (empty_a | (v >= low_a))
        points = jnp.where(put_a, points.at[t_a].set(v), points)
        age = jnp.where(put_a, age.at[t_a].set(now), age)
        owner = jnp.where(put_a, owner.at[t_a].set(g), owner)
        # rarest half: the most often seen score change goes first
        rarity = -count_of(points, seen_vals, seen_cnt).astype(jnp.float32)
        t_b, empty_b, low_b = weakest(~in_a, rarity, age)
        put_b = r & (empty_b | (-cnt_v >= low_b))
        points = jnp.where(put_b, points.at[t_b].set(v), points)
        age = jnp.where(put_b, age.at[t_b].set(now), age)
        owner = jnp.where(put_b, owner.at[t_b].set(g), owner)
        return (points, age, seen_vals, seen_cnt, owner), None

    n = cand_points.shape[0]
    init = (meta["points"], meta["age"], meta["seen_vals"], meta["seen_cnt"],
            jnp.full(slots, -1, jnp.int32))
    (points, age, seen_vals, seen_cnt, owner), _ = jax.lax.scan(
        offer, init, (jnp.arange(n), cand_points, rewarded))
    games = jnp.arange(n)[:, None]
    own_a = (owner[None] == games) & in_a[None]
    own_b = (owner[None] == games) & ~in_a[None]
    slot_a = jnp.where(own_a.any(1), own_a.argmax(1), slots)
    slot_b = jnp.where(own_b.any(1), own_b.argmax(1), slots)
    new = {**meta, "points": points, "age": age, "seen_vals": seen_vals,
           "seen_cnt": seen_cnt}
    return new, slot_a, slot_b

def reward_lead(cfg: Config):
    """Steps kept before the rewarded rollout (default: two rollouts)."""
    return cfg.reward_memory_lead or 2 * cfg.num_steps

def reward_span(cfg: Config):
    """Screens kept per reward-memory slot: 3 frames of history, the lead (by
    default the two rollouts before the rewarded one), the rewarded rollout, and
    the screen after it."""
    return 3 + reward_lead(cfg) + cfg.num_steps + 1


# ==============================================================================
# 6. One update: play, then learn (score network, curiosity network, Model 3)
# ==============================================================================

def make_optimizer(cfg: Config):
    lr = cfg.lr
    if cfg.lr_final != 1.0:
        updates = cfg.total_steps // (cfg.num_envs * cfg.num_steps)
        total = updates * cfg.num_epochs * cfg.num_minibatches  # gradient steps

        def lr(count):
            frac = count / total
            done = jnp.clip((frac - cfg.lr_decay_start)
                            / (1.0 - cfg.lr_decay_start), 0.0, 1.0)
            return cfg.lr * (1.0 - (1.0 - cfg.lr_final) * done)
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm), optax.radam(lr)
    )

def unstack(state, i):
    """Network and prior parameters of seed i."""
    return jax.tree.map(lambda x: x[i], (state[0], state[1]))


def make_update(cfg: Config, env, model: QEnsemble, tx, int_net, rnd_net, err_net,
                inv_net=None, tx_inv=None):
    num_updates = cfg.total_steps // (cfg.num_envs * cfg.num_steps)
    batch_size = cfg.num_envs * cfg.num_steps
    seq_len = cfg.num_steps
    n_seqs = int(cfg.replay_ratio * batch_size) // seq_len if cfg.replay else 0
    n_replayed = n_seqs * seq_len
    # sequences per update drawn from the reward memory (the rest: main memory)
    n_rm = round(cfg.reward_memory_share * n_seqs) if cfg.replay and cfg.reward_memory else 0
    assert n_rm < n_seqs or n_seqs == 0
    n_main = n_seqs - n_rm
    mixed = bool(n_rm) and cfg.reward_memory_keep == "mixed"
    assert cfg.reward_memory_keep in ("fifo", "mixed"), "use --reward_memory_keep fifo or mixed"
    assert not n_rm or reward_span(cfg) + seq_len < cfg.replay_steps, \
        "replay_steps must hold a whole reward-memory stretch"
    assert batch_size % cfg.num_minibatches == 0
    assert n_replayed % cfg.num_minibatches == 0
    envs = jnp.arange(cfg.num_envs)
    rescaled = bool(cfg.value_rescale)

    # Bonus strength of each parallel game
    strength = jnp.ones(cfg.num_envs)
    if cfg.bonus_mixed:
        greedy = cfg.num_envs // 4
        strength = jnp.concatenate([
            jnp.zeros(greedy), jnp.linspace(0.1, 1.0, cfg.num_envs - greedy)
        ])

    def apply_int(params, o):
        """Curiosity values (envs, actions). Shared: a head on the score torso,
        whose loss also trains the torso."""
        if cfg.shared:
            return int_net.apply(params["int"], model.features(params["ext"], o))[0]
        return int_net.apply(params["int"], o)[0]  # own network, one head

    def apply_err(params, o):
        """Model 3's predicted error (envs, actions). Shared: a head that reads
        the score torso without training it."""
        if cfg.shared:
            h = jax.lax.stop_gradient(model.features(params["ext"], o))
            return err_net.apply(params["err"], h)[0]
        return err_net.apply(params["err"], o)[0]

    def update(state, _):
        (params, prior_params, rnd_target_params, opt_state, env_state, obs,
         stats, n_update, key) = state[:9]
        extra = dict(state[9]) if len(state) > 9 else None

        progress = n_update / num_updates
        assert cfg.bonus_decay == 0 or cfg.bonus_decay > cfg.bonus_fade_start
        fade = (
            jnp.clip((cfg.bonus_decay - progress)
                     / (cfg.bonus_decay - cfg.bonus_fade_start), 0.0, 1.0)
            if cfg.bonus_decay > 0 else 1.0
        )

        def rnd_target(o):
            return jax.lax.stop_gradient(rnd_net.apply(rnd_target_params, o))

        def q_int(o):
            return apply_int(params, o)

        def bonus(q, o):
            """Raw bonus of each screen, before normalisation; both: (..., 2)."""
            if cfg.bonus == "disagree":
                return q.std(0).mean(-1)
            if cfg.bonus == "error":  # predicted error, averaged over actions
                return apply_err(params, o).mean(-1)
            if cfg.bonus == "both":
                return jnp.stack([q.std(0).mean(-1), apply_err(params, o).mean(-1)], -1)
            pred = rnd_net.apply(params["rnd"], o)
            return jnp.square(pred - rnd_target(o)).mean(-1)

        def embed(o):
            return inv_net.apply(extra["inv_params"], o, method=InverseModel.embed)

        def env_step(carry, _):
            env_state, obs, key, ex = carry
            key, k_rand, k_eps, k_mask = jax.random.split(key, 4)
            q = model(params["ext"], prior_params, obs)
            qi = q_int(obs)
            scores = q.mean(0) + (cfg.bonus_coef * fade * strength)[:, None] * qi
            rand = jax.random.randint(k_rand, (cfg.num_envs,), 0, NUM_ACTIONS)
            use_rand = jax.random.uniform(k_eps, (cfg.num_envs,)) < cfg.eps_final
            action = jnp.where(use_rand, rand, scores.argmax(-1))
            out = {}
            if ex is not None:
                out["first"] = ex["first"]  # obs is the first screen of a game
            if cfg.episodic:
                # A new game starts with an empty memory
                count = jnp.where(ex["first"], 0, ex["mem_count"])
                pos = jnp.where(ex["first"], 0, ex["mem_pos"])
                e = embed(obs)
                r_ep, mean_d2, any_found = episodic_novelty(
                    e, ex["mem"], count, ex["dm2"], cfg.episodic_k)
                ex = {**ex,
                      "mem": ex["mem"].at[envs, pos].set(e),
                      "mem_pos": (pos + 1) % cfg.episodic_slots,
                      "mem_count": jnp.minimum(count + 1, cfg.episodic_slots),
                      "dm2": jnp.where(any_found, jnp.where(
                          ex["dm2"] > 0, 0.99 * ex["dm2"] + 0.01 * mean_d2, mean_d2),
                          ex["dm2"])}
                out["ep_bonus"] = r_ep
            next_obs, env_state, reward, term, trunc, info = vstep(env, env_state, action)
            if ex is not None:
                ex = {**ex, "first": info["returned_episode"]}
            out.update({
                "obs": obs,
                "action": action,
                "bonus": bonus(q, obs),
                "reward": reward.astype(jnp.float32),
                # the game's own (unclipped) score change, for the mixed reward memory
                "points": info.get("env_reward", reward).astype(jnp.float32),
                "done": jnp.logical_or(term, trunc).astype(jnp.float32),
                "q_next": bootstrap_values(cfg, q),
                # was this the score network's own (greedy) choice?
                "greedy": (action == q.mean(0).argmax(-1)).astype(jnp.float32),
                "qi_next": qi.max(-1),
                "std": q.std(0)[jnp.arange(cfg.num_envs), action],
                "mask": jax.random.bernoulli(
                    k_mask, cfg.mask_prob, (cfg.num_envs, cfg.num_heads)
                ),
                "ep_done": info["returned_episode"],
                "ep_return": info["returned_episode_returns"],
                "ep_length": info["returned_episode_lengths"],
            })
            return (env_state, next_obs, key, ex), out

        (env_state, obs, key, extra), tr = jax.lax.scan(
            env_step, (env_state, obs, key, extra), None, cfg.num_steps
        )
        q_last = model(params["ext"], prior_params, obs)
        qi_last = q_int(obs)

        # Bonus for the screen that each action led to
        raw = jnp.concatenate([tr["bonus"][1:], bonus(q_last, obs)[None]])
        # Centre on this batch, and divide by a running spread. The running value
        # starts at 0 and is bias-corrected (as in Adam): starting it at 1 would make
        # the bonus hundreds of times too small for most of training.
        # (with bonus both: each of the two signals separately)
        var = 0.99 * stats + 0.01 * raw.var((0, 1))
        spread = jnp.sqrt(var / (1.0 - 0.99 ** (n_update + 1)))
        metrics_extra = {}
        if cfg.episodic:
            count = jnp.where(extra["first"], 0, extra["mem_count"])
            r_last = episodic_novelty(embed(obs), extra["mem"], count, extra["dm2"],
                                      cfg.episodic_k)[0]
            raw_ep = jnp.concatenate([tr["ep_bonus"][1:], r_last[None]])
            # NGU: lifelong novelty only scales the episodic reward, by 1 to 5
            lifelong = jnp.clip(1.0 + (raw - raw.mean()) / (spread + 1e-8), 1.0, 5.0)
            combined = raw_ep * lifelong
            var_ep = 0.99 * extra["stats_ep"] + 0.01 * combined.var()
            spread_ep = jnp.sqrt(var_ep / (1.0 - 0.99 ** (n_update + 1)))
            norm = jnp.clip((combined - combined.mean()) / (spread_ep + 1e-8), -1.0, 3.0)
            extra["stats_ep"] = var_ep
            metrics_extra.update({"int_episodic": raw_ep.mean(),
                                  "int_lifelong_mult": lifelong.mean()})
        else:
            norm = jnp.clip((raw - raw.mean((0, 1))) / (spread + 1e-8), -1.0, 3.0)
            if cfg.bonus == "both":
                norm = norm.mean(-1)
                metrics_extra.update({"int_bonus_raw_err": raw[..., 1].mean()})
                raw = raw[..., 0]  # the metrics below show the disagreement part
        if cfg.episodic:
            # The step that ends a game leads to the next game's first screen, which
            # is new to the emptied memory: it must not earn that novelty
            norm = jnp.where(tr["ep_done"], 0.0, norm)
        if cfg.survival_bonus > 0:
            norm = norm + cfg.survival_bonus  # every step alive earns some curiosity
        # (1 - gamma) keeps Q_curiosity around size 1 for int_scale = 1
        r_int = norm * (1.0 - cfg.gamma_int) * cfg.int_scale

        targets = lambda_returns(
            tr["reward"], tr["done"], tr["q_next"], bootstrap_values(cfg, q_last),
            cfg.gamma, cfg.lam, rescaled=rescaled,
            trace=tr["greedy"] if cfg.trace_cut else None,
        )
        # By default curiosity does not stop at the end of a game; with
        # survival_bonus it stops when a life or game ends, like the score does.
        # With episodic curiosity it stops at the end of a game (as in NGU):
        # otherwise losing the last life would lead straight into a new game whose
        # screens are all new again, which makes dying attractive (first 10M run,
        # 2026-11-30: games got shorter and scored nothing).
        if cfg.survival_bonus > 0:
            int_done = tr["done"]
        elif cfg.episodic:
            int_done = tr["ep_done"].astype(jnp.float32)
        else:
            int_done = jnp.zeros_like(tr["done"])
        targets_int = lambda_returns(
            r_int, int_done, tr["qi_next"][:, None],
            qi_last.max(-1)[None], cfg.gamma_int, cfg.lam,
        )[:, 0]

        def flat(x):
            return x.reshape(batch_size, *x.shape[2:])

        data = {
            "obs": flat(tr["obs"]),
            "action": flat(tr["action"]),
            "mask": flat(tr["mask"]).astype(jnp.float32),
            "target": flat(jnp.swapaxes(targets, 1, 2)),
            "target_int": flat(targets_int),
        }
        replayed = None

        if cfg.replay:
            key, k_seq, k_rmask = jax.random.split(key, 3)
            rb = extra["replay"]
            size = cfg.replay_steps
            # Store this rollout: newest frame, action, reward, end flags
            t_w = (rb["pos"] + jnp.arange(seq_len)) % size
            rb = {**rb,
                  "frames": rb["frames"].at[t_w].set(tr["obs"][:, :, -1]),
                  "action": rb["action"].at[t_w].set(tr["action"]),
                  "reward": rb["reward"].at[t_w].set(tr["reward"]),
                  "done": rb["done"].at[t_w].set(tr["done"]),
                  "first": rb["first"].at[t_w].set(tr["first"]),
                  "prio": rb["prio"].at[t_w].set(rb["prio_max"]),  # new: top priority
                  "pos": (rb["pos"] + seq_len) % size,
                  "filled": jnp.minimum(rb["filled"] + seq_len, size)}
            # A sequence starting at t needs t-3 (frame history) .. t+seq_len (the
            # screen after it) to be stored
            age = (rb["pos"] - 1 - jnp.arange(size)) % size
            ok = (age >= seq_len) & (age <= rb["filled"] - 4)
            window = jnp.stack([jnp.roll(rb["prio"], -j, 0) for j in range(seq_len)])
            seq_prio = SEQ_ETA * window.max(0) + (1 - SEQ_ETA) * window.mean(0)
            # In the first update nothing is complete yet: draw anything, weight 0
            any_ok = ok.any()
            p = jnp.where(ok[:, None], seq_prio ** cfg.replay_alpha, 0.0).ravel()
            p = jnp.where(any_ok, p / jnp.maximum(p.sum(), 1e-30), 1.0 / p.shape[0])
            pick = jax.random.choice(k_seq, p.shape[0], (n_main,), p=p)
            t0, env_i = pick // cfg.num_envs, pick % cfg.num_envs
            beta = cfg.replay_beta + (1.0 - cfg.replay_beta) * progress
            w = (ok.sum() * cfg.num_envs * p[pick]) ** (-beta)
            w = jnp.where(any_ok, w / w.max(), 0.0)
            # Rebuild the screens and score them with the current network
            t_seq = t0[:, None] + jnp.arange(seq_len + 1)  # (seqs, seq_len + 1)
            e_seq = jnp.broadcast_to(env_i[:, None], t_seq.shape)
            r_obs = frame_stacks(rb["frames"], rb["first"], t_seq, e_seq,
                                 blank_start=bool(cfg.ale))
            t_tr = t_seq[:, :-1] % size
            r_act = rb["action"][t_tr, e_seq[:, :-1]]  # (seqs, seq_len)
            r_rew = rb["reward"][t_tr, e_seq[:, :-1]]
            r_done = rb["done"][t_tr, e_seq[:, :-1]]
            if n_rm:
                rm = extra["reward_mem"]
                span, slots = reward_span(cfg), cfg.reward_memory
                # The rollout stored one update ago now has its next screen too: if
                # it earned points, copy it with the lead before it
                s_prev = (rb["pos"] - 2 * seq_len) % size
                rewarded = (rb["reward"][(s_prev + jnp.arange(seq_len)) % size] != 0).any(0)
                rewarded &= rb["filled"] >= span + seq_len
                seg = (s_prev - reward_lead(cfg) - 3 + jnp.arange(span)) % size
                keys = ("frames", "action", "reward", "done", "first")
                if mixed:
                    # keep the most points / the rarest score changes (mixed_keep);
                    # prev_points: each game's raw points in the rollout stored then
                    meta, slot_a, slot_b = mixed_keep(rm, rm["prev_points"], rewarded,
                                                      n_update)
                    rm = {**meta,
                          **{k: rm[k].at[:, slot_a].set(rb[k][seg], mode="drop")
                             .at[:, slot_b].set(rb[k][seg], mode="drop") for k in keys},
                          "prev_points": tr["points"].sum(0)}
                    filled = rm["age"] >= 0
                    rm["count"] = filled.sum()
                    p_slot = jnp.where(filled.any(), filled / jnp.maximum(filled.sum(), 1),
                                       1.0 / slots)
                else:
                    slot = jnp.where(rewarded, (rm["pos"] + jnp.cumsum(rewarded) - 1) % slots,
                                     slots)  # slots = out of range: not written
                    rm = {**rm, **{k: rm[k].at[:, slot].set(rb[k][seg], mode="drop")
                                   for k in keys},
                          "pos": (rm["pos"] + rewarded.sum()) % slots,
                          "count": jnp.minimum(rm["count"] + rewarded.sum(), slots)}
                extra["reward_mem"] = rm
                # Draw n_rm sequences from the stored stretches, uniformly
                k_slot, k_t0 = jax.random.split(jax.random.fold_in(k_seq, 1))
                if mixed:
                    m_slot = jax.random.choice(k_slot, slots, (n_rm,), p=p_slot)
                    metrics_extra.update({
                        "replay_rm_points_max": jnp.where(filled, rm["points"], -jnp.inf).max(),
                        "replay_rm_points_mean": (rm["points"] * filled).sum()
                        / jnp.maximum(filled.sum(), 1),
                        "replay_rm_kinds": (rm["seen_cnt"] > 0).sum()})
                else:
                    m_slot = jax.random.randint(k_slot, (n_rm,), 0, jnp.maximum(rm["count"], 1))
                m_t0 = jax.random.randint(k_t0, (n_rm,), 3, span - seq_len)
                m_t = m_t0[:, None] + jnp.arange(seq_len + 1)
                m_e = jnp.broadcast_to(m_slot[:, None], m_t.shape)
                r_obs = jnp.concatenate([r_obs, frame_stacks(
                    rm["frames"], rm["first"], m_t, m_e, blank_start=bool(cfg.ale))])
                m_tr, m_etr = m_t[:, :-1], m_e[:, :-1]
                r_act = jnp.concatenate([r_act, rm["action"][m_tr, m_etr]])
                r_rew = jnp.concatenate([r_rew, rm["reward"][m_tr, m_etr]])
                r_done = jnp.concatenate([r_done, rm["done"][m_tr, m_etr]])
                # full weight once anything is stored; nothing learned before
                w = jnp.concatenate([w, jnp.full(n_rm, (rm["count"] > 0).astype(w.dtype))])
                metrics_extra.update({"replay_reward_mem": rm["count"]})
            # scored in 8 parts to keep the network's working memory small
            parts = r_obs.reshape(8, -1, *r_obs.shape[2:])
            q_r = jax.lax.map(lambda o: model(params["ext"], prior_params, o), parts)
            q_r = jax.lax.stop_gradient(jnp.moveaxis(q_r, 1, 0).reshape(
                cfg.num_heads, n_seqs, seq_len + 1, NUM_ACTIONS))
            v = bootstrap_values(cfg, q_r)  # (heads, seqs, seq_len + 1)
            r_greedy = (r_act == q_r[:, :, :-1].mean(0).argmax(-1)).astype(jnp.float32)
            r_targets = lambda_returns(
                r_rew.T, r_done.T,
                jnp.moveaxis(v[..., :-1], 2, 0), v[..., -1], cfg.gamma, cfg.lam,
                rescaled=rescaled, trace=r_greedy.T if cfg.trace_cut else None,
            )  # (seq_len, heads, seqs)
            # New priorities (main memory only): the error of the mean over heads
            q_taken = jnp.take_along_axis(
                q_r[:, :, :-1], r_act[None, ..., None], axis=-1)[..., 0]
            td = jnp.abs(r_targets.mean(1).T - q_taken.mean(0))[:n_main]  # (seqs, seq_len)
            rb = {**rb,
                  "prio": jnp.where(any_ok, rb["prio"].at[t_tr, e_seq[:, :-1]].set(
                      td + 1e-6), rb["prio"]),
                  "prio_max": jnp.where(any_ok, jnp.maximum(rb["prio_max"], td.max()),
                                        rb["prio_max"])}
            extra["replay"] = rb
            n_r = n_replayed
            # screens stay in r_obs; each replayed transition points into it
            replayed = {
                "seq": jnp.repeat(jnp.arange(n_seqs), seq_len),
                "step": jnp.tile(jnp.arange(seq_len), n_seqs),
                "action": r_act.reshape(n_r),
                "mask": jax.random.bernoulli(
                    k_rmask, cfg.mask_prob, (n_r, cfg.num_heads)).astype(jnp.float32),
                # (seq_len, heads, seqs) -> (seqs, seq_len, heads), like seq/step
                "target": jnp.transpose(r_targets, (2, 0, 1)).reshape(n_r, cfg.num_heads),
                "weight": jnp.repeat(w, seq_len),
            }
            metrics_extra.update({"replay_prio_max": rb["prio_max"],
                                  # rewarded share of this update's replayed moves
                                  "replay_reward_frac": (r_rew != 0).mean(),
                                  # rewarded moves stored in the main memory
                                  "replay_rewards_stored": (rb["reward"] != 0).sum()})

        def loss_fn(params, mb):
            q = model(params["ext"], prior_params, mb["obs"])
            q = jnp.take_along_axis(q, mb["action"][None, :, None], axis=-1)[..., 0]
            err = jnp.square(q.T - mb["target"])
            m = mb["mask"] * mb["weight"][:, None]
            ext = 0.5 * (err * m).sum() / jnp.maximum(mb["mask"].sum(), 1.0)
            # curiosity, RND and Model 3 learn from new data only
            online = mb["online"]
            n_on = jnp.maximum(online.sum(), 1.0)
            qi = apply_int(params, mb["obs"])
            qi = jnp.take_along_axis(qi, mb["action"][:, None], axis=-1)[:, 0]
            intr = 0.5 * (jnp.square(qi - mb["target_int"]) * online).sum() / n_on
            rnd = 0.0
            if cfg.bonus == "rnd":
                rnd = (jnp.square(
                    rnd_net.apply(params["rnd"], mb["obs"]) - rnd_target(mb["obs"])
                ).mean(-1) * online).sum() / n_on
            errl = guess = 0.0
            if cfg.bonus in ("error", "both"):
                # How wrong the score network (mean over heads) actually was here
                target_err = jax.lax.stop_gradient(
                    jnp.abs(q.mean(0) - mb["target"].mean(1))
                )
                pred = apply_err(params, mb["obs"])
                pred = jnp.take_along_axis(pred, mb["action"][:, None], axis=-1)[:, 0]
                errl = 0.5 * (jnp.square(pred - target_err) * online).sum() / n_on
                # the loss of always guessing the average error: errl should beat it
                mean_err = (target_err * online).sum() / n_on
                guess = 0.5 * (jnp.square(target_err - mean_err) * online).sum() / n_on
            return ext + intr + rnd + errl, (ext, errl, guess)

        def learn(carry, idx):
            params, opt_state = carry
            idx_on, idx_r = idx
            mb = jax.tree.map(lambda x: x[idx_on], data)
            n_on = idx_on.shape[0]
            mb["weight"] = jnp.ones(n_on)
            mb["online"] = jnp.ones(n_on)
            if replayed is not None:  # add this minibatch's share of replay
                r = jax.tree.map(lambda x: x[idx_r], replayed)
                r_mb = {"obs": r_obs[r["seq"], r["step"]], "action": r["action"],
                        "mask": r["mask"], "target": r["target"],
                        "target_int": jnp.zeros(idx_r.shape[0]), "weight": r["weight"],
                        "online": jnp.zeros(idx_r.shape[0])}
                mb = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), mb, r_mb)
            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
            upd, opt_state = tx.update(grads, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), aux

        key, k_perm, k_perm_r = jax.random.split(key, 3)
        n_mb = cfg.num_epochs * cfg.num_minibatches

        def shuffled(k, n):
            return jax.vmap(lambda kk: jax.random.permutation(kk, n))(
                jax.random.split(k, cfg.num_epochs)).reshape(n_mb, -1)

        perms = shuffled(k_perm, batch_size)
        perms_r = shuffled(k_perm_r, n_replayed) if replayed is not None             else jnp.zeros((n_mb, 0), jnp.int32)
        (params, opt_state), losses = jax.lax.scan(
            learn, (params, opt_state), (perms, perms_r))

        if cfg.episodic:
            # One step for the embedding: which action led from each screen to the
            # next (not across the end of a game), on 256 of the games
            key, k_sub = jax.random.split(key)
            sub = jax.random.permutation(k_sub, cfg.num_envs)[:256]
            seq = jnp.concatenate([tr["obs"][:, sub], obs[sub][None]])
            o0 = seq[:-1].reshape(-1, *seq.shape[2:])
            o1 = seq[1:].reshape(-1, *seq.shape[2:])
            a = tr["action"][:, sub].reshape(-1)
            keep = 1.0 - tr["ep_done"][:, sub].reshape(-1).astype(jnp.float32)

            def inv_loss(p):
                logits = inv_net.apply(p, o0, o1)
                ce = optax.softmax_cross_entropy_with_integer_labels(logits, a)
                acc = (logits.argmax(-1) == a).astype(jnp.float32)
                n = jnp.maximum(keep.sum(), 1.0)
                return (ce * keep).sum() / n, (acc * keep).sum() / n

            (inv_l, inv_acc), g = jax.value_and_grad(inv_loss, has_aux=True)(
                extra["inv_params"])
            upd, extra["inv_opt"] = tx_inv.update(g, extra["inv_opt"], extra["inv_params"])
            extra["inv_params"] = optax.apply_updates(extra["inv_params"], upd)
            metrics_extra.update({"int_inv_loss": inv_l, "int_inv_acc": inv_acc})

        losses, err_losses, err_guess = losses
        metrics = {
            "loss": losses.mean(),
            "int_err_loss": jnp.mean(err_losses),
            "int_err_guess_loss": jnp.mean(err_guess),
            "q_mean": tr["q_next"].mean(),
            "disagreement": tr["std"].mean(),
            "ep_count": tr["ep_done"].sum(),
            "ep_return_sum": (tr["ep_done"] * tr["ep_return"]).sum(),
            "ep_length_sum": (tr["ep_done"] * tr["ep_length"]).sum(),
            "reward_abs_mean": jnp.abs(tr["reward"]).mean(),
            "int_bonus_raw": raw.mean(),
            "int_bonus_std": raw.std(),
            "int_norm_std": norm.std(),  # should be near 1
            "int_r_mean": r_int.mean(),  # about 0 by default; positive with survival_bonus
            "int_q": tr["qi_next"].mean(),
            "int_q_spread": tr["qi_next"].std(),
            # share of moves that were the score network's own choice
            "int_greedy_share": tr["greedy"].mean(),
            **metrics_extra,
        }
        new_state = (params, prior_params, rnd_target_params, opt_state, env_state,
                     obs, var, n_update + 1, key)
        if extra is not None:
            new_state = new_state + (extra,)
        return new_state, metrics

    return update, num_updates

def setup(cfg: Config, seeds):
    assert cfg.bonus in ("disagree", "rnd", "error", "both"), \
        "use --bonus disagree, rnd, error or both"
    assert not (cfg.bonus == "both" and cfg.episodic), "episodic takes one bonus"
    env = make_env(
        cfg.game, cfg.sticky_actions, native=cfg.native_downscale, color=cfg.color,
        ale=cfg.ale, num_envs=cfg.num_envs,
    )
    model = QEnsemble(cfg)
    # Starting at 0 avoids random action preferences drowning the real signal
    int_net = HeadedNet(1, channels=(16, 32, 32), hidden=256, zero_heads=True)
    rnd_net = RndNet()
    # same input and same size as the score network; one value per action
    err_net = HeadedNet(1)
    if cfg.shared:  # heads on the score network's torso instead
        int_net, err_net = Head(zero=True), Head()
    inv_net = InverseModel() if cfg.episodic else None
    # fixed learning rate: the embedding takes one step per update
    tx_inv = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.radam(cfg.lr))

    def labels(params):  # separate optimiser (and clipping) for each network
        return {k: jax.tree.map(lambda _: k, v) for k, v in params.items()}

    tx = optax.multi_transform(
        {k: make_optimizer(cfg) for k in ("ext", "int", "rnd", "err")}, labels
    )
    update, num_updates = make_update(cfg, env, model, tx, int_net, rnd_net, err_net,
                                      inv_net, tx_inv)

    def make_state(seed, start=None):
        key = jax.random.PRNGKey(seed)
        key, k_ext, k_env, k_int, k_pred, k_tgt = jax.random.split(key, 6)
        ext, prior = model.init(k_ext)
        obs0 = jnp.zeros((1, 4, 84, 84, model.channels), jnp.uint8)
        head_in = model.features(ext, obs0) if cfg.shared else obs0
        params = {
            "ext": ext,
            "int": int_net.init(k_int, head_in),
            "rnd": rnd_net.init(k_pred, obs0),
            # own key, so the other networks start exactly as in earlier runs
            "err": err_net.init(jax.random.fold_in(jax.random.PRNGKey(seed), 7), head_in),
        }
        if start is not None:  # ALE: games already started (outside jit)
            obs, env_state = start
        else:
            obs, env_state = vreset(env, jax.random.split(k_env, cfg.num_envs))
            if cfg.desync_steps:
                obs, env_state = desync(env, obs, env_state,
                                        jax.random.fold_in(k_env, 1), cfg.desync_steps)
        state = (params, prior, rnd_net.init(k_tgt, obs0), tx.init(params), env_state,
                 obs, jnp.zeros(2) if cfg.bonus == "both" else jnp.float32(0.0),
                 jnp.int32(0), key)
        if not (cfg.episodic or cfg.replay):
            return state  # exactly the state of earlier runs
        n = cfg.num_envs
        extra = {"first": jnp.zeros(n, bool)}
        if cfg.episodic:
            inv_params = inv_net.init(jax.random.fold_in(jax.random.PRNGKey(seed), 8),
                                      obs0, obs0)
            extra.update({
                "inv_params": inv_params, "inv_opt": tx_inv.init(inv_params),
                "mem": jnp.zeros((n, cfg.episodic_slots, inv_net.dim)),
                "mem_count": jnp.zeros(n, jnp.int32), "mem_pos": jnp.zeros(n, jnp.int32),
                "dm2": jnp.float32(0.0), "stats_ep": jnp.float32(0.0),
            })
        if cfg.replay:
            size = cfg.replay_steps
            extra["replay"] = {
                "frames": jnp.zeros((size, n) + obs.shape[2:], jnp.uint8),
                "action": jnp.zeros((size, n), jnp.int32),
                "reward": jnp.zeros((size, n)),
                "done": jnp.zeros((size, n)),
                "first": jnp.zeros((size, n), bool),
                "prio": jnp.zeros((size, n)),
                "prio_max": jnp.float32(1.0),
                "pos": jnp.int32(0), "filled": jnp.int32(0),
            }
            if cfg.reward_memory:
                span, slots = reward_span(cfg), cfg.reward_memory
                extra["reward_mem"] = {
                    "frames": jnp.zeros((span, slots) + obs.shape[2:], jnp.uint8),
                    "action": jnp.zeros((span, slots), jnp.int32),
                    "reward": jnp.zeros((span, slots)),
                    "done": jnp.zeros((span, slots)),
                    "first": jnp.zeros((span, slots), bool),
                    "pos": jnp.int32(0), "count": jnp.int32(0),
                }
                if cfg.reward_memory_keep == "mixed":  # see mixed_keep
                    extra["reward_mem"].update({
                        "points": jnp.zeros(slots), "age": jnp.full(slots, -1, jnp.int32),
                        "seen_vals": jnp.zeros(RARITY_VALUES),
                        "seen_cnt": jnp.zeros(RARITY_VALUES, jnp.int32),
                        "prev_points": jnp.zeros(n),
                    })
        return state + (extra,)

    if getattr(env, "batched", False):  # ALE: one seed, games started outside jit
        assert len(seeds) == 1, "ALE runs take one seed"
        start = env.restart(seeds[0], cfg.desync_steps)
        state = jax.jit(make_state, static_argnums=0)(seeds[0], start)
        states = jax.tree.map(lambda x: x[None], state)
    else:
        states = jax.jit(jax.vmap(make_state))(jnp.array(seeds))
    setup.env = env  # for restart_games after a resume
    return env, model, update, num_updates, states

def restart_games(state, desync_steps=1000):
    """ALE: the emulators can't be saved in a snapshot, so after a resume the
    games start fresh, each advanced by its own number of random steps."""
    env = getattr(setup, "env", None)
    if getattr(env, "batched", False):
        obs, env_state = env.restart(int(state[7][0]), desync_steps)  # seed: update count
        state = (state[:4] + (jax.tree.map(lambda x: x[None], env_state), obs[None])
                 + state[6:])
    return state

def empty_replay(state):
    """After a resume the replay frames were not saved: start the memory empty."""
    if len(state) > 9 and "replay" in state[9]:
        extra = dict(state[9])
        rb = dict(extra["replay"])
        rb["filled"] = jnp.zeros_like(rb["filled"])
        extra["replay"] = rb
        state = state[:9] + (extra,)
    return state

MIXED_KEYS = ("points", "age", "seen_vals", "seen_cnt", "prev_points")

def mixed_leaf(path):
    """State parts added by --reward_memory_keep mixed (see train's new_leaf): a
    run paused with the plain reward memory can continue with the mixed one."""
    keys = [getattr(k, "key", None) for k in path]
    return "reward_mem" in keys and keys[-1] in MIXED_KEYS

def score_params(state, i):
    """The score-seeking network and its prior: the only ones test games use."""
    params, prior = unstack(state, i)
    return params["ext"], prior


# ==============================================================================
# 7. Tests, saving, snapshots and the training loop
# ==============================================================================

def save_run(cfg: Config, params, prior_params):
    path = RUNS_DIR / cfg.name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (path / "params.msgpack").write_bytes(
        flax.serialization.to_bytes({"params": params, "prior": prior_params})
    )

def save_checkpoint(cfg: Config, step: int, params, prior_params):
    path = RUNS_DIR / cfg.name / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"step_{step:09d}.msgpack").write_bytes(
        flax.serialization.to_bytes({"params": params, "prior": prior_params})
    )

def load_run(name: str):
    path = RUNS_DIR / name
    saved = json.loads((path / "config.json").read_text())
    # Runs saved before these options existed used neither of them
    legacy = {"double_q": 0, "native_downscale": 0, "half_precision": 0}
    cfg = Config(**{**legacy, **saved})
    model = QEnsemble(cfg)
    params, prior = model.init(jax.random.PRNGKey(0))
    tree = flax.serialization.from_bytes(
        {"params": params, "prior": prior}, (path / "params.msgpack").read_bytes()
    )
    return cfg, model, tree["params"], tree["prior"]


def make_eval(cfg: Config, env, model: QEnsemble):
    """Greedy games on the mean over heads. Returns each game's first-episode score.

    Plays up to cfg.eval_steps steps and stops as soon as every game has ended
    (before 2026-11-30 it always played all eval_steps; scores are the same,
    disagreement is now averaged over the steps actually played).
    score_mean counts finished games only (as before); score_all also counts the
    points so far of games still running at the limit (the Atari convention of
    scoring at the cap), so games that stall don't just drop out.
    """
    n = cfg.eval_envs
    if getattr(env, "batched", False):
        env = env.with_num_envs(n)  # separate test games

    def evaluate(params, prior_params, key):
        obs, state = vreset(env, jax.random.split(key, n))

        def step(carry):
            obs, state, finished, score, running, spread, t = carry
            q = model(params, prior_params, obs)
            action = q.mean(0).argmax(-1)
            spread = spread + q.std(0)[jnp.arange(n), action].mean()
            obs, state, reward, _, _, info = vstep(env, state, action)
            first = info["returned_episode"] & ~finished
            score = jnp.where(first, info["returned_episode_returns"], score)
            # points of the first game so far
            running = jnp.where(finished | first, running,
                                running + info.get("env_reward", reward))
            return (obs, state, finished | info["returned_episode"], score, running,
                    spread, t + 1)

        def keep_going(carry):
            finished, t = carry[2], carry[6]
            return (t < cfg.eval_steps) & ~finished.all()

        init = (obs, state, jnp.zeros(n, bool), jnp.zeros(n), jnp.zeros(n), 0.0,
                jnp.int32(0))
        _, _, finished, score, running, spread, t = jax.lax.while_loop(
            keep_going, step, init)
        return {
            "score_all": jnp.where(finished, score, running).mean(),
            "finished": finished.sum(),
            "score_mean": (score * finished).sum() / jnp.maximum(finished.sum(), 1),
            "score_min": jnp.where(finished, score, jnp.inf).min(),
            "score_max": jnp.where(finished, score, -jnp.inf).max(),
            "disagreement": spread / jnp.maximum(t, 1),
            "steps_played": t,
        }

    return jax.jit(evaluate)

SNAPSHOT_SKIP_BYTES = 512 * 2**20

def _save_snapshot(path, state, info):
    """Everything needed to continue: the full training state and loop position.

    Written to a temporary file first and then renamed, so a crash while saving
    never leaves a broken snapshot. Arrays over SNAPSHOT_SKIP_BYTES (only the
    replay memory's frames) are not saved: they would cost GBs every few minutes,
    and the replay memory simply refills after a resume (see after_resume).
    """
    leaves = jax.tree.leaves(state)
    arrays = {
        f"a{i}": (np.zeros(0, np.uint8) if x.nbytes > SNAPSHOT_SKIP_BYTES
                  else np.asarray(jax.device_get(x)))
        for i, x in enumerate(leaves)
    }
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, info=np.array(json.dumps(info)), **arrays)
    os.replace(tmp, path)

def _load_snapshot(path, state, new_leaf=None):
    """Fill a freshly built state (same structure) with the saved values.

    new_leaf(key path) -> bool marks parts of the state that a newer option added:
    if the snapshot has exactly the other parts, those are loaded and the new parts
    keep their starting values (e.g. switching on the mixed reward memory mid-run).
    """
    paths_leaves, treedef = jax.tree_util.tree_flatten_with_path(state)
    leaves = [x for _, x in paths_leaves]
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        n_saved = sum(1 for k in z.files if k.startswith("a"))
        saved = [z[f"a{i}"] for i in range(n_saved)]
    keep = [True] * len(leaves)
    if n_saved != len(leaves) and new_leaf is not None:
        keep = [not new_leaf(p) for p, _ in paths_leaves]
        print(f"snapshot from before {len(leaves) - sum(keep)} new state parts: "
              "they start fresh", flush=True)
    assert n_saved == sum(keep), "snapshot does not match this run's settings"
    it = iter(saved)
    out = []
    for k, b in zip(keep, leaves):
        if not k:
            out.append(b)
            continue
        a = next(it)
        skipped = a.size == 0 and b.nbytes > SNAPSHOT_SKIP_BYTES
        assert skipped or a.shape == b.shape, "snapshot does not match this run's settings"
        out.append(b if skipped else jnp.asarray(a, dtype=b.dtype))
    return jax.tree.unflatten(treedef, out), info

def train(cfg: Config, seeds, log_every: int = 10, builder=None, get_params=None,
          after_resume=None, new_leaf=None):
    """Train one agent per seed, all at once on the GPU.

    Seed s is saved as runs/<name>_s<s>.

    Pause and resume: the run can be stopped at any time and continued later by
    running the same command again.
      - Ctrl+C, or creating a file named PAUSE in the first seed's run folder,
        saves a snapshot after the current chunk (a few seconds) and exits.
      - A snapshot is also saved every SNAPSHOT_MINUTES (default 10), so after a
        crash or power cut at most that much training is lost.
      - Running the same command again continues from the snapshot. Logs are cut
        back to the snapshot, so nothing is counted twice.
      - When the run is complete a DONE file is written, and running the
        command again does nothing.
    Returns "done" or "paused".
    """
    configs = [replace(cfg, seed=s, name=f"{cfg.name}_s{s}") for s in seeds]
    main_dir = RUNS_DIR / configs[0].name
    snapshot, done_file, pause_file = (
        main_dir / "resume.npz", main_dir / "DONE", main_dir / "PAUSE"
    )
    if done_file.exists():
        print(f"{main_dir.name} is already complete (delete {done_file} to retrain)")
        return "done"
    resuming = snapshot.exists()
    # The random game starts are part of the saved state, so skip them on resume
    build_cfg = replace(cfg, desync_steps=0) if resuming else cfg
    env, model, update, num_updates, state = (builder or setup)(build_cfg, seeds)
    get_params = get_params or unstack
    # donate: the new state reuses the old state's memory (the replay memory
    # would otherwise exist twice)
    run_chunk = jax.jit(
        jax.vmap(lambda s: jax.lax.scan(update, s, None, log_every)),
        donate_argnums=0,
    )
    if getattr(env, "batched", False):  # ALE: one seed, no vmap over seeds
        assert len(seeds) == 1, "ALE runs take one seed"

        def one_seed(s):
            s, m = jax.lax.scan(update, jax.tree.map(lambda x: x[0], s), None, log_every)
            return jax.tree.map(lambda x: x[None], (s, m))

        run_chunk = jax.jit(one_seed, donate_argnums=0)
    # test_on_cpu: checkpoint_tester.py (a separate CPU process) tests the saved
    # checkpoints and writes trajectory.csv; training only saves them
    evaluate = None if cfg.test_on_cpu else make_eval(cfg, env, model)

    def save():
        for i, c in enumerate(configs):
            save_run(c, *get_params(state, i))

    steps_per_chunk = log_every * cfg.num_envs * cfg.num_steps
    num_chunks = max(1, num_updates // log_every)
    every = max(1, num_chunks // cfg.num_checkpoints)
    first_chunk, seconds_before = 0, 0.0
    log_paths = [RUNS_DIR / c.name / "log.csv" for c in configs]
    # with test_on_cpu, trajectory.csv belongs to checkpoint_tester.py
    traj_paths = [] if cfg.test_on_cpu else [
        RUNS_DIR / c.name / "trajectory.csv" for c in configs]
    if resuming:
        state, info = _load_snapshot(snapshot, state, new_leaf)
        if after_resume is not None:  # e.g. mark the (unsaved) replay memory empty
            state = after_resume(state)
        first_chunk, seconds_before = info["chunk"], info["seconds"]
        for p, size in zip(log_paths + traj_paths, info["log_sizes"] + info["traj_sizes"]):
            with open(p, "r+b") as f:  # drop rows written after the snapshot
                f.truncate(size)
        print(f"resuming {main_dir.name} at {first_chunk * steps_per_chunk:,} of "
              f"{num_chunks * steps_per_chunk:,} steps", flush=True)
    for c in configs:
        (RUNS_DIR / c.name).mkdir(parents=True, exist_ok=True)
    mode = "a" if resuming else "w"
    files = [open(p, mode, newline="") for p in log_paths]
    traj_files = [open(p, mode, newline="") for p in traj_paths]
    writers = traj_writers = None

    def make_writers(fs, row):
        ws = [csv.DictWriter(f, fieldnames=list(row)) for f in fs]
        for w, f in zip(ws, fs):
            if f.tell() == 0:
                w.writeheader()
        return ws

    reached = {"step": None}  # stop_at_target: when the first seed's test reached it

    def checkpoint(step):
        nonlocal traj_writers
        for i, c in enumerate(configs):
            params, prior = get_params(state, i)
            save_checkpoint(c, step, params, prior)
            if evaluate is None:
                continue
            # The same test games at every checkpoint
            ev = jax.device_get(evaluate(params, prior, jax.random.PRNGKey(10_000)))
            row = {"steps": step, **{k: float(v) for k, v in ev.items()}}
            if traj_writers is None:
                traj_writers = make_writers(traj_files, row)
            traj_writers[i].writerow(row)
            traj_files[i].flush()
            print(
                f"    test games [{c.name}] at {step:,}: score {row['score_mean']:.2f} "
                f"({int(row['finished'])}/{cfg.eval_envs} finished)",
                flush=True,
            )
            if (cfg.stop_at_target and i == 0 and step > 0
                    and row["score_all"] >= cfg.target_score):
                reached["step"] = step
                print(f"    TARGET reached: {row['score_all']:.2f} >= {cfg.target_score} "
                      f"at {step:,} steps", flush=True)

    pause = {"requested": False}

    def on_signal(signum, frame):
        pause["requested"] = True
        print("\npause requested: saving after this chunk...", flush=True)

    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    every_seconds = 60 * float(os.environ.get("SNAPSHOT_MINUTES", "10"))

    def take_snapshot(chunk):
        info = {
            "chunk": chunk, "seconds": seconds_before + time.time() - start,
            "log_sizes": [f.tell() for f in files],
            "traj_sizes": [f.tell() for f in traj_files],
        }
        _save_snapshot(snapshot, state, info)

    start = time.time()
    last_snapshot = time.time()
    if not resuming:
        checkpoint(0)
    try:
        for chunk in range(first_chunk, num_chunks):
            state, metrics = run_chunk(state)
            metrics = jax.device_get(metrics)
            rows = []
            for i in range(len(seeds)):
                m = {k: v[i] for k, v in metrics.items()}
                episodes = float(m["ep_count"].sum())
                rows.append({
                    "steps": (chunk + 1) * steps_per_chunk,
                    "seconds": round(seconds_before + time.time() - start, 1),
                    "episodes": int(episodes),
                    "return": m["ep_return_sum"].sum() / episodes if episodes else "",
                    "length": m["ep_length_sum"].sum() / episodes if episodes else "",
                    "loss": m["loss"].mean(),
                    "q_mean": m["q_mean"].mean(),
                    "disagreement": m["disagreement"].mean(),
                    "reward_abs": m["reward_abs_mean"].mean(),
                })
                rows[-1].update({k: m[k].mean() for k in m if k.startswith(("int_", "replay_"))})
            if writers is None:
                writers = make_writers(files, rows[0])
            for w, f, row in zip(writers, files, rows):
                w.writerow(row)
                f.flush()
            rets = " ".join(
                f"{r['return']:7.2f}" if r["episodes"] else "      -" for r in rows
            )
            dis = " ".join(f"{r['disagreement']:.3f}" for r in rows)
            print(
                f"{rows[0]['steps']:>10,} steps {rows[0]['seconds']:>7}s  "
                f"return {rets}  disagreement {dis}",
                flush=True,
            )
            if (chunk + 1) % every == 0 or chunk + 1 == num_chunks:
                checkpoint(rows[0]["steps"])
                save()
            if chunk + 1 == num_chunks or reached["step"] is not None:
                break
            if pause_file.exists():
                pause["requested"] = True
            if pause["requested"] or time.time() - last_snapshot > every_seconds:
                take_snapshot(chunk + 1)
                last_snapshot = time.time()
                if pause["requested"]:
                    pause_file.unlink(missing_ok=True)
                    print(f"PAUSED at {(chunk + 1) * steps_per_chunk:,} steps. "
                          "Run the same command again to continue.", flush=True)
                    return "paused"
                print(f"    (snapshot saved at {(chunk + 1) * steps_per_chunk:,} steps)",
                      flush=True)
    finally:
        for f in files + traj_files:
            f.close()
        for s, h in old_handlers.items():
            signal.signal(s, h)
    save()
    note = (f" (target {cfg.target_score} reached at {reached['step']:,} steps)"
            if reached["step"] is not None else "")
    done_file.write_text(f"finished {time.strftime('%Y-%m-%d %H:%M')}{note}\n")
    snapshot.unlink(missing_ok=True)
    pause_file.unlink(missing_ok=True)
    return "done"

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0", help="comma separated, e.g. 0,1,2")
    for field in fields(Config):
        if field.name != "seed":
            parser.add_argument(
                f"--{field.name}", type=type(field.default), default=field.default
            )
    args = vars(parser.parse_args())
    seeds = [int(s) for s in args.pop("seeds").split(",")]
    return Config(**args), seeds


if __name__ == "__main__":
    cfg, seeds = parse_args()
    status = train(
        replace(cfg, explore="intrinsic"), seeds,
        builder=setup, get_params=score_params,
        after_resume=lambda s: restart_games(empty_replay(s)),
        new_leaf=mixed_leaf,
    )
    sys.exit(3 if status == "paused" else 0)  # 3 = paused
