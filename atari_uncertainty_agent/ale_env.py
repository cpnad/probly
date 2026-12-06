"""The original Atari games (ALE, via ale-py's ROMs) as a batched training env.

ale-py's vector env emulates all games in C++ threads and can be called from
inside jitted JAX code (its `xla` interface), so the training loop stays the
same. It is set up like our JAXtari env: full 18 actions, sticky actions,
4-frame skip with max-pooling, 84x84 colour or grayscale, 4-frame stacks, up to
30 no-ops and FIRE at the start, 108,000-frame cap.

Unlike a JAXtari env this one is batched: `vreset` and `vstep` work on all games
at once (common.vreset / common.vstep pick the right call), and it can't be
vmapped over seeds (one seed per run).

What the training code sees, as with JAXtari's wrappers:
  reward: the sign of the score change; info["env_reward"]: the raw change
  term:   a life lost or the game over (as episodic_life)
  info["returned_episode"], ["returned_episode_returns"], ["returned_episode_lengths"]:
          a whole game ended, its raw score and length (as LogWrapper)
ale-py restarts a finished game on the *next* step (that step ignores the
action, gives no reward, and returns the new game's first screen). That step is
where the finished game is reported, and it is marked done, so nothing is
learned across the restart.

The emulators' state lives in C++ and can't be saved in a pause snapshot: after
a resume the games restart (`restart`).
"""

import jax
import jax.numpy as jnp
import numpy as np
from ale_py.vector_env import AtariVectorEnv

# JAXtari names -> ALE ROM names, where they differ
ROM_NAMES = {"beamrider": "beam_rider", "montezumarevenge": "montezuma_revenge",
             "spaceinvaders": "space_invaders", "mspacman": "ms_pacman",
             "privateeye": "private_eye", "choppercommand": "chopper_command",
             "videopinball": "video_pinball", "yarsrevenge": "yars_revenge",
             "bankheist": "bank_heist", "fishingderby": "fishing_derby",
             "namethisgame": "name_this_game", "roadrunner": "road_runner",
             "timepilot": "time_pilot", "upndown": "up_n_down",
             "wizardofwor": "wizard_of_wor", "doubledunk": "double_dunk",
             "kungfumaster": "kung_fu_master", "icehockey": "ice_hockey",
             "battlezone": "battle_zone", "demonattack": "demon_attack",
             "crazyclimber": "crazy_climber", "starGunner": "star_gunner"}


class AleEnv:
    batched = True

    def __init__(self, game, num_envs, sticky_actions=0.25, color=False):
        self.game, self.num_envs = game, num_envs
        self.sticky_actions, self.color = sticky_actions, color
        self.vec = AtariVectorEnv(
            ROM_NAMES.get(game, game), num_envs,
            repeat_action_probability=sticky_actions, full_action_space=True,
            grayscale=not color, reward_clipping=False,
            episodic_life=False, life_loss_info=True,  # life loss = term, game goes on
            noop_max=30, use_fire_reset=True, max_num_frames_per_episode=108_000,
            img_height=84, img_width=84, stack_num=4, frameskip=4, maxpool=True,
        )
        self.handle, self._xla_reset, self._xla_step = self.vec.xla()

    def with_num_envs(self, n):
        """A separate set of games (e.g. the 64 test games)."""
        return AleEnv(self.game, n, self.sticky_actions, self.color)

    def _obs(self, obs):
        return obs if self.color else obs[..., None]  # (n, 4, 84, 84, channels)

    def _state(self, handle, frame):
        n = self.num_envs
        return {"handle": handle, "ret": jnp.zeros(n), "length": jnp.zeros(n, jnp.int32),
                "frame": frame.astype(jnp.int32)}

    def vreset(self, keys):
        """Reset all games; keys: (num_envs, 2), one PRNG key per game."""
        seeds = jax.vmap(lambda k: jax.random.randint(k, (), 0, 2**31 - 1))(keys)
        handle, (obs, info) = self._xla_reset(self.handle, seeds.astype(jnp.int32))
        return self._obs(obs), self._state(handle, info["episode_frame_number"])

    def vstep(self, state, action):
        handle, (obs, raw, term, trunc, info) = self._xla_step(
            state["handle"], action.astype(jnp.int32))
        raw = raw.astype(jnp.float32)
        frame = info["episode_frame_number"].astype(jnp.int32)
        restarted = frame < state["frame"]  # this step began a new game
        ret = state["ret"] + raw
        length = state["length"] + 1
        info = {
            "returned_episode": restarted,
            "returned_episode_returns": state["ret"],  # the finished game's score
            "returned_episode_lengths": state["length"],
            "env_reward": raw,
            "lives": info["lives"],
        }
        new_state = {"handle": handle,
                     "ret": jnp.where(restarted, raw, ret),
                     "length": jnp.where(restarted, 1, length),
                     "frame": frame}
        term = term | restarted  # no learning across the restart
        return self._obs(obs), new_state, jnp.sign(raw), term, trunc, info

    def restart(self, seed, desync_steps=0):
        """Fresh games (outside jit), optionally each advanced by its own number
        of random steps (0..desync_steps-1) so they don't start and end together.
        Returns (obs, env_state) as jax arrays."""
        rng = np.random.default_rng(seed)
        obs, info = self.vec.reset(seed=int(rng.integers(2**31 - 1)))
        if desync_steps:
            start = rng.integers(0, desync_steps, self.num_envs)
            for t in range(desync_steps):
                mask = start == t
                if mask.any():
                    self.vec.reset(seed=rng.integers(0, 2**31 - 1, int(mask.sum())),
                                   options={"reset_mask": mask})
                obs, _, _, _, info = self.vec.step(
                    rng.integers(0, 18, self.num_envs).astype(np.int32))
        frame = jnp.asarray(info["episode_frame_number"])
        return jnp.asarray(self._obs(obs)), self._state(jnp.asarray(self.handle), frame)
