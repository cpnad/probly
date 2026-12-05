"""Train the independent scenario epsilon-greedy ensemble."""
import argparse
import csv
import fcntl
import json
from dataclasses import asdict
from pathlib import Path

import evaluate
from scenario_selection.selection import (
    CONFIG, ROOT, SEED, DQNEnsemble, atomic_json, digest, folder, fresh,
    make_pool, np, paths, torch,
)
from train import counts, save_agent, train_member

ARCHIVE = ROOT / 'results/matched_scenario_selection'
GROUP = 'epsilon_selection'


def initialize(out, size, stages, epsilon, evaluation_n, group=GROUP):
    out.mkdir(parents=True, exist_ok=True)
    config = dict(stages=stages, stage_size=size, members=3, init_seeds=[SEED+i for i in range(3)],
                  schedule_seed=SEED, pool_seed=13602026, pool_size=10000, dqn=asdict(CONFIG),
                  horizon=16, candidates=8, temperature=1., evaluation_seed=17830000,
                  evaluation_n=evaluation_n, scenario_epsilon=epsilon)
    if group == 'diversity_selection':
        config.pop('scenario_epsilon')
        config['selection_measure'] = 'probly_epistemic_entropy'
        config['quartile_boundary'] = 'searchsorted_right'
        config['tie_break'] = 'first_argmax'
    if group == 'variance_selection':
        config['selection_measure'] = 'probly_population_q_variance_mean_actions_mean_observations'
        config['tie_break'] = 'first_argmax'
    if group == 'epsilon_decay_selection':
        config['scenario_epsilon_schedule'] = [[0, 1.], [50000, 1.], [150000, .8],
                                               [250000, .6], [350000, .4], [500000, .25], [750000, .25]]
    manifest = out / 'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
            raise ValueError('Run configuration changed')
    else:
        if any(out.glob('*/member_*')):
            raise ValueError('Unidentified checkpoints')
        atomic_json(manifest, config)
    pool = make_pool(13602026, 10000)[0]
    archived_pool = np.load(ARCHIVE / 'pool.npy')
    if not np.array_equal(pool, archived_pool):
        raise ValueError('Generated trajectory pool differs from archive')
    poolpath = out / 'pool.npy'
    if poolpath.exists():
        if not np.array_equal(np.load(poolpath), archived_pool):
            raise ValueError('Saved trajectory pool differs from archive')
    else:
        with (out / 'pool.tmp').open('wb') as f:
            np.save(f, pool)
        (out / 'pool.tmp').replace(poolpath)
    expected = json.loads((ARCHIVE / 'initial_weights.json').read_text())
    if expected['baseline'] != expected['probly']:
        raise ValueError('Archived initialization hashes differ')
    hashes = []
    for member in range(3):
        dest = folder(out, group, member)
        dest.mkdir(parents=True, exist_ok=True)
        agent = fresh(member, False)
        h = digest(agent.online_network)
        if h != expected['baseline'][member] or digest(agent.target_network.network) != h:
            raise ValueError('Initial weights differ from archive')
        path = paths(group, 0, out)[member]
        if not path.exists():
            save_agent(agent, path)
        saved = torch.load(path, weights_only=True)
        if any(not torch.equal(v, agent.online_network.state_dict()[k]) for k, v in saved['online_network'].items()):
            raise ValueError('Saved initial checkpoint differs from archive')
        if not (dest / 'account_0.json').exists():
            atomic_json(dest / 'account_0.json', counts())
        hashes.append(h)
    atomic_json(out / 'initial_weights.json', {group: hashes, 'archive_verified': True})
    return pool


def evaluate_stage(out, step, n, group=GROUP):
    dest = out / f'evaluation_{step}'
    if (dest / 'summary.json').exists():
        return
    # rollouts uses the same held-out case generator and metrics as the original run.
    old_groups = evaluate.GROUPS
    try:
        evaluate.GROUPS = (group,)
        rows = evaluate.rollouts(out, step, n)
    finally:
        evaluate.GROUPS = old_groups
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    historical_path = ARCHIVE / f'evaluation_{step}/summary.json'
    historical = json.loads(historical_path.read_text()) if n == 100 and historical_path.exists() else None
    summary = {}
    for condition in evaluate.CONDITIONS:
        rs = [r for r in rows if r['condition'] == condition]
        metrics = {k: float(np.mean([r[k] for r in rs])) for k in evaluate.METRICS}
        metrics.update(n=len(rs), catches=sum(r['caught'] for r in rs))
        entry = {group: metrics}
        if historical:
            for old in ('baseline', 'probly'):
                entry[old] = historical[condition][old]
                entry[f'difference_vs_{old}'] = {k: metrics[k] - entry[old][k] for k in evaluate.METRICS}
        summary[condition] = entry
    atomic_json(dest / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--scenario-epsilon', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.scenario_epsilon <= 1:
        parser.error('scenario epsilon must be between 0 and 1')
    out = ROOT / ('outputs/epsilon_selection_pilot' if args.pilot else 'outputs/epsilon_selection')
    size, stages, n = (800, 2, 2) if args.pilot else (50000, 15, 100)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        pool = initialize(out, size, stages, args.scenario_epsilon, n)
        evaluate_stage(out, 0, n)
        for stage in range(stages):
            ensemble = DQNEnsemble.from_checkpoints(paths(GROUP, stage * size, out))
            for member in range(3):
                train_member(out, GROUP, member, stage, size, pool, ensemble, args.scenario_epsilon)
            evaluate_stage(out, (stage + 1) * size, n)
    print('Training and evaluation complete', flush=True)


if __name__ == '__main__':
    main()
