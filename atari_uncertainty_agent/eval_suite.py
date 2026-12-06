"""Play some games with saved model weights and report the points. No training.

The agent plays normally: it takes the action with the highest average value over
its heads, with no random moves and no curiosity. Points are the game's real score.

    python uncertainty_agent/eval_suite.py pong_ucb
    python uncertainty_agent/eval_suite.py freeway_ucb_s0 --games 50
    python uncertainty_agent/eval_suite.py runs/freeway_ucb_s0/checkpoints/step_004915200.msgpack
"""

import argparse
import json
from pathlib import Path

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from envs import make_env, vreset, vstep
from model import RUNS_DIR, Config, QEnsemble

SEED = 424_242  # the same games for every model; not used in training


def load_weights(path):
    """path: a run name or folder (final weights), or a .msgpack file."""
    path = Path(path)
    if not path.exists():
        path = RUNS_DIR / path
    if path.is_dir():
        path = path / "params.msgpack"
    run = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    saved = json.loads((run / "config.json").read_text())
    # runs saved before these options existed used neither of them
    legacy = {"double_q": 0, "native_downscale": 0, "half_precision": 0}
    cfg = Config(**{**legacy, **saved})
    model = QEnsemble(cfg)
    params, prior = model.init(jax.random.PRNGKey(0))
    tree = flax.serialization.from_bytes(
        {"params": params, "prior": prior}, path.read_bytes()
    )
    return cfg, model, tree["params"], tree["prior"]


def play(weights, games=20, max_steps=10_000, no_time_limit=False):
    """Returns (game name, points of each finished game, number unfinished)."""
    cfg, model, params, prior = load_weights(weights)
    if cfg.ale:  # the Atari cap of 108,000 frames ends every game within 27,000 steps
        max_steps = max(max_steps, 28_000)  # (+ the restart step after the cap)
    env = make_env(
        cfg.game, cfg.sticky_actions, native=cfg.native_downscale, color=cfg.color,
        no_time_limit=no_time_limit, ale=cfg.ale, num_envs=games,
    )

    @jax.jit
    def run_chunk(obs, state, finished, points, running):
        def step(carry, _):
            obs, state, finished, points, running = carry
            action = model(params, prior, obs).mean(0).argmax(-1)
            obs, state, reward, _, _, info = vstep(env, state, action)
            ended = info["returned_episode"]
            points = jnp.where(
                ended & ~finished, info["returned_episode_returns"], points
            )
            running = jnp.where(finished | ended, running,
                                running + info.get("env_reward", reward))
            return (obs, state, finished | ended, points, running), None

        return jax.lax.scan(step, (obs, state, finished, points, running), None, 500)[0]

    key = jax.random.PRNGKey(SEED)
    obs, state = vreset(env, jax.random.split(key, games))
    finished, points, running = jnp.zeros(games, bool), jnp.zeros(games), jnp.zeros(games)
    for _ in range(0, max_steps, 500):
        obs, state, finished, points, running = run_chunk(
            obs, state, finished, points, running)
        if finished.all():
            break
    finished = np.asarray(finished)
    # unfinished games count with their points so far (scored at the step limit)
    all_points = np.where(finished, np.asarray(points), np.asarray(running))
    return cfg.game, np.asarray(points)[finished], int((~finished).sum()), all_points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", help="run name, folder or .msgpack file")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--no_time_limit", action="store_true",
                        help="turn off the game's own clock (Surround); games then "
                             "run to the score limit or the 30-minute Atari cap")
    args = parser.parse_args()
    for weights in args.weights:
        game, points, unfinished, all_points = play(
            weights, args.games, max_steps=28_000 if args.no_time_limit else 10_000,
            no_time_limit=args.no_time_limit,
        )
        if len(points):
            text = (f"{points.mean():.2f} points on average over {len(points)} games "
                    f"(min {points.min():.0f}, max {points.max():.0f})")
        else:
            text = "no game finished"
        if unfinished:
            text += (f"; {unfinished} games did not finish (counting them with their "
                     f"points so far: {all_points.mean():.2f} over {len(all_points)} games)")
        print(f"{weights}: {game}: {text}", flush=True)
        jax.clear_caches()
