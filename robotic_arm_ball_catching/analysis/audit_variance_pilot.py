"""Audit the variance pilot without changing its checkpoints or selections."""

import csv
import hashlib
import gzip
import json

import numpy as np
import torch

import evaluate
from agents.variance import ProblyQVarianceEstimator
from scenario_selection.selection import ROOT, DQNEnsemble, RandomizedBallCatch, atomic_json, candidates, digest, paths, probe
from train import restore
from train_variance import GROUP


def main():
    out = ROOT / 'outputs/variance_selection/pilot'
    torch.set_num_threads(1)
    config = json.loads((out / 'config.json').read_text())
    assert (config['members'], config['candidates'], config['horizon'], config['scenario_epsilon']) == (3, 8, 16, 0.)
    pool = np.load(out / 'pool.npy')
    np.testing.assert_array_equal(pool, np.load(ROOT / 'results/matched_scenario_selection/pool.npy'))
    hashes = json.loads((out / 'initial_weights.json').read_text())[GROUP]
    archive = json.loads((ROOT / 'results/matched_scenario_selection/initial_weights.json').read_text())
    assert hashes == archive['baseline'] == archive['probly']
    audit = dict(config=config, initial_hashes=hashes, records_verified=0, probes_replayed=0,
                 restored_members=0, evaluation_rows_verified=0)
    estimator = ProblyQVarianceEstimator()
    env = RandomizedBallCatch()
    try:
        for member in range(3):
            dest = out / GROUP / f'member_{member}'
            records = [json.loads(x) for x in (dest / 'selections.jsonl').read_text().splitlines()]
            targets = {tuple(record['key']): record['batch_sha256'] for record in records}
            for historical in ('baseline', 'probly'):
                found = {}
                archived_path = ROOT / f'results/matched_scenario_selection/{historical}/member_{member}/selections.jsonl.gz'
                with gzip.open(archived_path, 'rt') as f:
                    for line in f:
                        entry = json.loads(line)
                        key = tuple(entry['key'])
                        if key in targets:
                            found[key] = entry['batch_sha256']
                        if len(found) == len(targets):
                            break
                assert found == targets
            for record in records:
                specs = candidates(pool, record['key'])
                assert record['batch_sha256'] == hashlib.sha256(json.dumps(specs).encode()).hexdigest()
                assert record['candidates'] == specs and len(record['scores']) == 8
                assert record['scenario_epsilon'] == 0. and record['selected'] == int(np.argmax(record['scores']))
                chosen = specs[record['selected']]
                assert record['selected_index'] == chosen['index'] and record['selected_physics'] == chosen['physics']
                audit['records_verified'] += 1
            for stage in range(2):
                stage_records = [r for r in records if r['key'][1] == stage]
                assert stage_records
                ensemble = DQNEnsemble.from_checkpoints(paths(GROUP, stage * 800, out))
                for record in (stage_records[0], stage_records[-1]):
                    lengths, scores = probe(env, ensemble, record['candidates'], estimator)
                    assert lengths == record['lengths']
                    np.testing.assert_allclose(scores, record['scores'], rtol=0., atol=0.)
                    audit['probes_replayed'] += 1
            restored, state = restore(dest / 'resume.pt', env)
            final = DQNEnsemble.from_checkpoints([paths(GROUP, 1600, out)[member]])
            assert state['stats']['training'] == 1600
            assert digest(restored.online_network) == digest(final.members[0])
            audit['restored_members'] += 1
    finally:
        env.close()
    original_groups = evaluate.GROUPS
    try:
        evaluate.GROUPS = (GROUP,)
        for step in (0, 800, 1600):
            expected = evaluate.rollouts(out, step, 2)
            with (out / f'evaluation_{step}/episodes.csv').open() as f:
                actual = list(csv.DictReader(f))
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected, strict=True):
                for key in ('condition', 'scenario', 'seed', 'release', 'physics', 'caught', 'length'):
                    assert str(a[key]) == str(b[key])
                for key in evaluate.METRICS:
                    np.testing.assert_allclose(float(a[key]), b[key], rtol=0, atol=0)
                assert float(a['early_q_variance']) >= 0
                audit['evaluation_rows_verified'] += 1
    finally:
        evaluate.GROUPS = original_groups
    audit['archive_candidate_hash_matches'] = 2 * audit['records_verified']
    audit['passed'] = True
    atomic_json(out / 'pilot_audit.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k != 'config'}, indent=2))


if __name__ == '__main__':
    main()
