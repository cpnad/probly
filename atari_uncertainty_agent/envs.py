"""Environments: every game the agent has been trained on, as the agent sees it.

- JAXtari games (the game runs on the GPU, in JAX): pong, freeway, kangaroo,
  surround, skiing, venture, beamrider, montezumarevenge.
- Original Atari games (ale-py ROMs, run on the CPU and called from JAX): --ale 1.

make_env builds one game with the same pipeline for every game: sticky actions 0.25,
all 18 Atari actions, lives as episode ends for learning, 4-frame skip with max
pooling, 84x84 screens (colour or grayscale), 4 stacked frames, rewards clipped to
their sign. apply_game_fixes / REWARD_FIXES repair JAXtari game files that were wrong
(game bugs, not learning tweaks); montezuma_maps.py and venture_maps.py rebuild maps
that the replacement sprite pack broke.
"""

import jax
import jax.numpy as jnp

import jaxtari
from jaxtari.wrappers import AtariWrapper, JaxtariWrapper, LogWrapper, PixelObsWrapper

NUM_ACTIONS = 18


class NegateReward(JaxtariWrapper):
    """Flips the sign of the game's reward.

    JAXtari's Surround (checked 2026-11-26) gives the agent the opponent's score
    minus its own: the agent plays player 2, but the reward is computed for player 1.
    A random player loses 10-0 and is told it won +10.
    """

    def step(self, state, action):
        obs, state, reward, done, info = self._env.step(state, action)
        return obs, state, -reward, done, info

REWARD_FIXES = {"surround": NegateReward}

def apply_game_fixes(game: str):
    """Fixes that must be in place before the game is built.

    Venture: after entering a room, JAXtari puts the player only 2 px from that
    room's exit (entry offset 6 vs. exit padding 4), so a single step leaves again.
    The first trained agent got stuck flipping in and out of a door. With 14 the
    player starts 10 px further in (checked 2026-11-28).

    Skiing: `successful_gates` starts at 20 and counts DOWN as gates are passed,
    so it is the number of gates not passed. JAXtari's end penalty used
    20 - successful_gates (the gates passed) as "missed gates", so passing every
    gate cost -10,000 and missing every gate cost 0. Here the penalty is 500 per
    gate actually missed, as in ALE (checked 2026-11-29). The time penalty of
    every other step is unchanged. The penalty is also paid only once: the
    frame-skip wrapper steps a finished game 3 more times, which paid it 4x
    (fixed 2026-11-30).
    """
    if game == "venture":
        from jaxtari.games import jax_venture
        jax_venture.SPAWN_BOUNDARY_OFFSET_ENTER = 14.0
        jax_venture._build_venture_static_data.cache_clear()
    if game == "skiing":
        from jaxtari.games import jax_skiing

        def _get_reward(self, previous_state, state):
            if not self.consts.USE_ORIGINAL_ALE_REWARD:
                return (previous_state.successful_gates
                        - state.successful_gates).astype(jnp.float32)
            missed_gates = state.successful_gates  # gates never passed
            end_penalty = -(missed_gates * 500.0)
            step_reward = self.consts.ORIGINAL_SCORES[state.step_count % 3]
            done = self._get_done(state)
            # The frame-skip wrapper keeps stepping a finished game for the rest of
            # its 4 frames, and the original code paid the end penalty on each of
            # them (4x). Pay it once, on the frame the game ends; nothing after.
            just_ended = jnp.logical_and(done, jnp.logical_not(self._get_done(previous_state)))
            reward = jnp.where(done, jnp.where(just_ended, end_penalty, 0.0), step_reward)
            return reward.astype(jnp.float32)

        jax_skiing.JaxSkiing._get_reward = _get_reward

def make_env(
    game: str, sticky_actions: float = 0.25, mods=None, native: bool = False,
    color: bool = False, no_time_limit: bool = False, ale: bool = False,
    num_envs: int = None,
):
    if ale:  # the original game; batched over num_envs games (see ale_env.py)
        from ale_env import AleEnv
        return AleEnv(game, num_envs, sticky_actions, color)
    apply_game_fixes(game)
    env = jaxtari.make(game, mods=mods)
    if no_time_limit and hasattr(env.consts, "MAX_STEPS"):
        # Surround's own clock (1000 ticks). The usual Atari cap of 108,000 frames
        # (30 minutes, AtariWrapper) still applies.
        env.consts = env.consts.replace(MAX_STEPS=2**30)
    if game in REWARD_FIXES:
        env = REWARD_FIXES[game](env)
    env = AtariWrapper(
        env,
        sticky_actions=sticky_actions,
        episodic_life=True,
        first_fire=True,
        noop_max=30,
        full_action_space=True,
    )
    # With mods, AtariWrapper only changes the outer mod wrapper's action set, so
    # the game underneath would misread the 18 actions. Set it at every level.
    inner = env._env
    while inner is not None:
        if hasattr(inner, "ACTION_SET"):
            inner.ACTION_SET = jnp.arange(NUM_ACTIONS, dtype=jnp.int32)
        inner = inner.__dict__.get("_env")
    env = PixelObsWrapper(
        env,
        do_pixel_resize=True,
        pixel_resize_shape=(84, 84),
        grayscale=not color,
        use_native_downscaling=bool(native),
        frame_stack_size=4,
        frame_skip=4,
        max_pooling=True,
        clip_reward=True,  # the only reward is the sign of the score change
    )
    return LogWrapper(env)

def vreset(env, keys):
    """Reset one game per key (batched ALE env or vmapped JAXtari env)."""
    if getattr(env, "batched", False):
        return env.vreset(keys)
    return jax.vmap(env.reset)(keys)

def vstep(env, state, action):
    """Step all games (batched ALE env or vmapped JAXtari env)."""
    if getattr(env, "batched", False):
        return env.vstep(state, action)
    return jax.vmap(env.step)(state, action)

def desync(env, obs, state, key, max_steps):
    """Advance each game by its own random number of random-action steps."""
    n = obs.shape[0]
    k_len, k_act = jax.random.split(key)
    length = jax.random.randint(k_len, (n,), 0, max_steps)

    def step(carry, x):
        obs, state = carry
        t, k = x
        action = jax.random.randint(k, (n,), 0, NUM_ACTIONS)
        new_obs, new_state, *_ = jax.vmap(env.step)(state, action)
        move = t < length
        pick = lambda new, old: jnp.where(
            move.reshape((n,) + (1,) * (new.ndim - 1)), new, old
        )
        return (pick(new_obs, obs), jax.tree.map(pick, new_state, state)), None

    xs = (jnp.arange(max_steps), jax.random.split(k_act, max_steps))
    (obs, state), _ = jax.lax.scan(step, (obs, state), xs)
    return obs, state
