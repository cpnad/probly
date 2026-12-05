"""Train the independent maximum raw Q-variance scenario-selection ensemble."""

import argparse
import csv
import fcntl
import json
from dataclasses import asdict

import numpy as np
import torch

import evaluate
from agents.variance import ProblyQVarianceEstimator
from scenario_selection.evaluation_scenarios import scenarios
from scenario_selection.selection import (
    ROOT, DQNEnsemble, ProblyUncertaintyEstimator, RandomizedBallCatch, atomic_json, paths,
)
from train import train_member
from train_epsilon import ARCHIVE, initialize

GROUP = 'variance_selection'


def evaluate_stage(out, step, n):
    """Evaluate frozen members on the historical cases with distinct score units."""
    dest = out / f'evaluation_{step}'
    if (dest / 'summary.json').exists():
        return
    ensemble = DQNEnsemble.from_checkpoints(paths(GROUP, step, out))
    entropy = ProblyUncertaintyEstimator()
    variance = ProblyQVarianceEstimator()
    env = RandomizedBallCatch()
    rows = []
    try:
        for condition, i, release, physics, seed in scenarios(n, 17830000):
            obs, _ = env.reset(seed=seed, options=dict(release=release, physics=physics))
            early_entropy, early_variance, velocities, actions = [], [], [], []
            reward = 0.
            while True:
                q = ensemble.q_values(obs)
                if len(early_entropy) < 5:
                    early_entropy.append(float(entropy.estimate(q).epistemic))
                    early_variance.append(float(variance.estimate(q).epistemic))
                action = int(q.mean(0).argmax())
                obs, r, terminated, truncated, info = env.step(action)
                actions.append(action)
                velocities.append(env.data.qvel[:4].copy())
                reward += r
                if terminated or truncated:
                    break
            rows.append(dict(group=GROUP, condition=condition, scenario=i, seed=seed,
                release=json.dumps(release.tolist()), physics=json.dumps(asdict(physics)),
                caught=int(info['caught']), length=len(actions), reward=reward,
                early_uncertainty=float(np.mean(early_entropy)),
                early_q_variance=float(np.mean(early_variance)),
                velocity_change=float(np.linalg.norm(np.diff(velocities, axis=0), axis=1).mean())
                    if len(velocities) > 1 else 0.,
                action_switch_rate=float(np.mean(np.diff(actions) != 0)) if len(actions) > 1 else 0.))
    finally:
        env.close()
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    historical_path = ARCHIVE / f'evaluation_{step}/summary.json'
    historical = json.loads(historical_path.read_text()) if n == 100 and historical_path.exists() else None
    summary = {}
    for condition in evaluate.CONDITIONS:
        selected = [r for r in rows if r['condition'] == condition]
        metrics = {k: float(np.mean([r[k] for r in selected])) for k in (*evaluate.METRICS, 'early_q_variance')}
        metrics.update(n=len(selected), catches=sum(r['caught'] for r in selected))
        entry = {GROUP: metrics}
        if historical:
            for old in ('baseline', 'probly'):
                entry[old] = historical[condition][old]
                entry[f'difference_vs_{old}'] = {k: metrics[k] - entry[old][k] for k in evaluate.METRICS}
        summary[condition] = entry
    atomic_json(dest / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    root = ROOT / 'outputs/variance_selection'
    out = root / 'pilot' if args.pilot else root
    size, stages, n = (800, 2, 2) if args.pilot else (50000, 15, 100)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        pool = initialize(out, size, stages, 0., n, group=GROUP)
        evaluate_stage(out, 0, n)
        for stage in range(stages):
            ensemble = DQNEnsemble.from_checkpoints(paths(GROUP, stage * size, out))
            for member in range(3):
                train_member(out, GROUP, member, stage, size, pool, ensemble, scenario_epsilon=0.)
            evaluate_stage(out, (stage + 1) * size, n)
    print('Variance training and evaluation complete', flush=True)


if __name__ == '__main__':
    main()
