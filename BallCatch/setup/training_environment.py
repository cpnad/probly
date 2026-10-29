"""Training and evaluation environment for the BallCatch replication.

Copy of two frozen helper modules (see results/NAME_MAP.md), merged and trimmed to what training and
testing use:

* the Step 2 ``common.py``: movement-aware environment with the chosen cup geometry, the mixed
  training pool and its episode stream, the dev throws and the greedy evaluation;
* from the D1 ``bc.py``: the episode horizon, ``rollout`` and the throw-hash helpers.

Left out of ``bc.py``: the movement-margin code, the hash check of an older training pool and the
frozen-ensemble loader (which imported the team's shared learner). None of them is used by training or
testing; the feasible-throw metric reads the margins stored in the test throw file. The reproduction
check in ``training/reproduce_one_run.py`` confirms the trimmed copy trains bit-identical weights.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from environment.movement_timing import TimingAdjustedBallCatch
from environment.physics_randomization import Physics, sample_physics
from environment.throw_scenarios import scenarios
from evaluation.catch_summary import catch_summary
from evaluation.episode_rollout import rollout_ensemble

BALLCATCH = Path(__file__).resolve().parents[1]
TRAINING = BALLCATCH / "training"
CURVE_MANIFESTS = ("existing", "pilot")  # 100 ID + 100 OOD dev throws
POOL_FILE = TRAINING / "mixed_training_pool.npz"
STREAM_KEY = 20261218_21
HORIZON = 47
ID_GROUPS = ("nominal", "familiar")
OOD_GROUPS = ("unseen",)


# ---------------------------------------------------------------- throws


def scenario_rows(n: int, seed: int, groups=ID_GROUPS + OOD_GROUPS, split: str = "") -> list[dict]:
    """Throw dicts from the original generator, keeping only the requested physics groups."""
    rows = []
    for group, i, release, physics, episode_seed in scenarios(n, seed):
        if group in groups:
            rows.append(
                {
                    "scenario": f"{split}:{seed}:{group}:{i}",
                    "split": split,
                    "physics_group": group,
                    "domain": "OOD" if group in OOD_GROUPS else "ID",
                    "case": i,
                    "kind": "challenge" if i % 2 else "standard",
                    "release": np.asarray(release).tolist(),
                    "physics": asdict(physics),
                    "seed": int(episode_seed),
                }
            )
    return rows


def scenario_hash(release, physics=None, seed=None) -> str:
    """Hash of release (rounded to 1e-12), physics and episode seed. Releases alone when the others are None."""
    payload = {"release": [round(float(v), 12) for v in release]}
    if physics is not None:
        payload["physics"] = {k: round(float(v), 12) for k, v in dict(physics).items()}
    if seed is not None:
        payload["seed"] = int(seed)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def release_hash(release) -> str:
    return scenario_hash(release)


def load_dev(names=CURVE_MANIFESTS) -> list[dict]:
    """Dev throws used for the learning curves. Refuses anything that is not a dev row."""
    rows = []
    for name in names:
        for row in json.loads((TRAINING / f"dev_throws_{name}.json").read_text()):
            if row["split"] != "dev":
                raise ValueError("non-dev row in a dev throw file")
            rows.append(row)
    return rows


# ---------------------------------------------------------------- environment


def make_env(cup_geometry: str = "fixed_045") -> TimingAdjustedBallCatch:
    """Movement-aware BallCatch360 with the chosen cup geometry."""
    return TimingAdjustedBallCatch(cup_geometry=cup_geometry)


def load_pool() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(POOL_FILE)
    return data["releases"], data["kinds"]


class PoolStreamEnv(TimingAdjustedBallCatch):
    """Training environment: ``reset(seed=base + i)`` plays episode i of the stream for ``key``.

    Episode i draws a pool release uniformly and physics from ``sample_physics`` (familiar range),
    both from ``default_rng([STREAM_KEY, key, i])``. Arms trained with the same key see the same
    episode sequence (common random numbers). Runs reset with base = seed * 100000.
    """

    def __init__(self, releases: np.ndarray, key: int, base: int, cup_geometry: str = "fixed_045") -> None:
        super().__init__(cup_geometry=cup_geometry)
        self.releases, self.key, self.base = releases, key, base

    def episode(self, i: int) -> dict:
        rng = np.random.default_rng([STREAM_KEY, self.key, i])
        idx = int(rng.integers(len(self.releases)))
        return {"index": idx, "release": self.releases[idx], "physics": sample_physics(rng), "seed": int(rng.integers(2**31))}

    def reset(self, *, seed=None, options=None):
        if options is None and seed is not None:
            spec = self.episode(seed - self.base)
            return super().reset(seed=spec["seed"], options={"release": spec["release"], "physics": spec["physics"]})
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------- evaluation


def rollout(env: TimingAdjustedBallCatch, members, scenario: dict) -> dict:
    """One movement-aware episode with common random numbers: same release, physics and seed for every model."""
    options = {"release": scenario["release"], "physics": Physics(**scenario["physics"])}

    def reset():
        return env.reset(seed=scenario["seed"], options=options)[0]

    log = rollout_ensemble(members, reset, env.step, HORIZON)
    info = log.info
    return {
        "log": log,
        "caught": int(info["caught"]),
        "intercepted": int(info["intercepted"]),
        "steps": int(env.steps),
        "terminated": int(info["terminated"]),
        "truncated": int(info["truncated"]),
        "return": float(log.rewards.sum()),
    }


def evaluate(members, scenarios, env) -> tuple[list[dict], np.ndarray]:
    """Greedy on the mean Q of ``members`` (read-only), common random numbers per throw.

    Returns one row per throw (for ``catch_summary``) and the visited member Q-values (T, K, A).
    ``margin`` is the privileged movement margin stored with each throw (>= 0 means feasible).
    """
    rows, qs = [], []
    for sc in scenarios:
        out = rollout(env, members, sc)
        q = out["log"].q_values
        qs.append(q)
        rows.append({
            "scenario": sc["scenario"],
            "split": sc["domain"],
            "kind": sc["kind"],
            "margin": float(sc["privileged_margin_s"]),
            "caught": bool(out["caught"]),
            "steps": out["steps"],
            "return": out["return"],
            "q0_mean_max": float(q[0].mean(0).max()),
        })
    return rows, np.concatenate(qs)


def q_stats(q: np.ndarray) -> dict:
    """Per-member max and mean Q over visited states, q: (T, K, A)."""
    return {
        "member_max": q.max(axis=(0, 2)).tolist(),
        "member_mean": q.mean(axis=(0, 2)).tolist(),
        "max": float(q.max()),
        "finite": bool(np.isfinite(q).all()),
    }


__all__ = ["Physics", "catch_summary"]
