"""End-to-End-Tests über alle Umgebungen und Budgets.

Laufen nicht bei einem normalen `pytest`, sondern nur gezielt:

    pytest -m e2e                       # alle Umgebungen, Budget "smoke" (wenige Minuten)
    pytest -m "e2e and learning"        # Lerntests mit Budget "short" (deutlich länger)

JAXtari-Tests werden übersprungen, solange keine Sprites installiert sind
(`python -m jaxtari.install_sprites`).
"""

import numpy as np
import pytest

from agents import VARIANTS, make_config, run
from envs import ENVS, make_env

pytestmark = pytest.mark.e2e

SMOKE_VARIANTS = ["dqn", "boot_prior", "ens_switch", "ens_switch_prior"]


def _make_or_skip(name: str):
    try:
        return make_env(name)
    except RuntimeError as e:
        if "SPRITES" in str(e).upper():
            pytest.skip("JAXtari-Sprites fehlen: python -m jaxtari.install_sprites")
        raise


@pytest.mark.parametrize("env_name", ENVS)
def test_env_contract(env_name):
    env = _make_or_skip(env_name)
    obs = env.reset(0)
    assert obs.shape == (env.obs_dim,) and obs.dtype == np.float32
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs, r, term, trunc = env.step(int(rng.integers(env.n_actions)))
        assert obs.shape == (env.obs_dim,) and np.isfinite(obs).all() and np.isfinite(r)
        if term or trunc:
            obs = env.reset(1)


@pytest.mark.parametrize("budget", ["smoke"])
@pytest.mark.parametrize("variant", SMOKE_VARIANTS)
@pytest.mark.parametrize("env_name", ENVS)
def test_smoke_budget(env_name, variant, budget):
    _make_or_skip(env_name)
    cfg = make_config(env_name, budget=budget, eval_points=2, eval_episodes=1)
    r = run(env_name, variant, seed=0, cfg=cfg)
    assert r.total_steps == ENVS[env_name].budgets[budget]
    assert len(r.eval_returns) == 2 and all(np.isfinite(r.eval_returns))


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_variants_deepsea(variant):
    r = run("deepsea10", variant, seed=0, cfg=make_config("deepsea10", total_steps=1000, eval_points=2, eval_episodes=1))
    assert len(r.episode_returns) == 100


# ---------------------------------------------------------------- Lerntests (Budget "short")
# Schwellen sind bewusst großzügig: sie sollen Fehler finden, keine Bestwerte messen.
LEARNING = [
    ("deepsea10", "boot_prior", 0.5),  # mindestens 2 von 3 Seeds lösen Deep Sea 10
    ("deepsea10", "ens_switch_prior", 0.5),
    ("cartpole", "dqn", 100.0),  # Zufall schafft ca. 20
]


@pytest.mark.learning
@pytest.mark.parametrize(("env_name", "variant", "threshold"), LEARNING)
def test_learns_with_short_budget(env_name, variant, threshold):
    cfg = make_config(env_name, budget="short", eval_points=4, eval_episodes=3)
    finals = [run(env_name, variant, seed=s, cfg=cfg).final_eval for s in range(3)]
    assert np.median(finals) >= threshold, finals
