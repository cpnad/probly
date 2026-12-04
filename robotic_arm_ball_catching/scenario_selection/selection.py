"""Fresh experiment configuration, deterministic allocation and paired probing."""
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenario_selection.trajectory_sampling import make_pool
from agents import DQNAgent, DQNConfig, DQNEnsemble, ProblyUncertaintyEstimator
from environment.physics_randomization import RandomizedBallCatch, sample_physics

OUT = ROOT / 'outputs/training'
PILOT = ROOT / 'outputs/pilot'
GROUPS = ('random_selection', 'uncertainty_selection')
SEED = 836021
CONFIG = DQNConfig(learning_rate=.0005, gamma=.985, min_replay_size=600,
                   target_sync_interval=450, epsilon_end=.06, epsilon_decay=.99987)


def atomic_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def folder(out, group, member):
    assert group in GROUPS and member in range(3)
    return out / group / f'member_{member}'


def paths(group, step, out=OUT):
    return [folder(out, group, m) / f'step_{int(step)}.pt' for m in range(3)]


def common(out=OUT):
    sets = [{int(p.stem.split('_')[1]) for p in folder(out,g,m).glob('step_*.pt')}
            for g in GROUPS for m in range(3)]
    return sorted(set.intersection(*sets))


def digest(model):
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.detach().numpy().tobytes())
    return h.hexdigest()


def fresh(m, pilot):
    return DQNAgent(30, 7, config=CONFIG, seed=SEED + m + 100 * pilot)


def candidates(pool, key):
    rng = np.random.default_rng([SEED, 1, *key])
    specs = []
    for _ in range(8):
        idx = int(rng.integers(len(pool)))
        specs.append(dict(index=idx, release=pool[idx].tolist(), physics=asdict(sample_physics(rng)),
                          seed=int(rng.integers(2**31))))
    return specs


def uniform_index(key):
    return int(np.random.default_rng([SEED, 2, *key]).integers(8))


def reset(env, spec):
    return env.reset(seed=spec['seed'], options={k:spec[k] for k in ('release', 'physics')})[0]


def probe(env, ensemble, specs, estimator):
    lengths, traces = [], []
    for spec in specs:
        obs = reset(env, spec)
        trace = []
        for _ in range(16):
            q = ensemble.q_values(obs)
            if estimator is not None:
                trace.append(q)
            obs, _, term, trunc, _ = env.step(int(q.mean(0).argmax()))
            if term or trunc:
                break
        lengths.append(env.steps)
        if estimator is not None:
            trace.append(ensemble.q_values(obs))
            traces.extend(trace)
    scores = []
    if estimator is not None:
        values = torch.stack(traces, dim=1)
        assert values.shape == (3, sum(lengths) + 8, 7)
        u = estimator.estimate(values).epistemic.numpy()
        scores = [float(x.mean()) for x in np.split(u, np.cumsum(np.add(lengths, 1))[:-1])]
        assert np.isfinite(scores).all()
    return lengths, scores
