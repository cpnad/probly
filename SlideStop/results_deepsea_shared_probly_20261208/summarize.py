import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(r'C:\Users\yanku\Documents\Codex\2026-11-25\zon\outputs\deepsea_shared_probly_20261208')
baseline = Path(r'C:\Users\yanku\Desktop\probly\SlideStop\results_deepsea_shared_dqn_01')
def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

records = []
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, variant in zip(axes, ['dqn', 'ens_eps', 'ens_ucb']):
    for seed in [7, 17, 27]:
        folder = (baseline if variant == 'dqn' else root) / f'{variant}_seed{seed}'
        config = json.loads((folder/'config.json').read_text())
        assert config['steps'] == 10000 and config['gamma'] == .99 and config['env'] == 'deepsea10'
        train = read(folder/'training.csv')
        ev = read(folder/'evaluation.csv')
        assert len(train) == 1000 and len(ev) == 30
        rewards = np.array([float(r['reward']) for r in train])
        returns = [float(r['reward']) for r in ev]
        positive = [int(r['step']) for r in train if float(r['reward']) > 0]
        rec = dict(method=variant, seed=seed, mean_reward=float(np.mean(returns)),
                   success_rate=float(np.mean(np.array(returns)>0)),
                   first_training_success_step=min(positive) if positive else None,
                   training_success_episodes=len(positive), train_seconds=config['train_seconds'])
        if variant == 'ens_ucb':
            decisions = read(folder/'decisions.csv')
            active = [r for r in decisions if int(r['ucb'])]
            assert len(decisions) == 10000 and len(active) == 7000
            rec['ucb_changed_actions'] = sum(int(r['changed_by_ucb']) for r in active)
            rec['mean_selected_sigma_during_ucb'] = float(np.mean([float(r['sigma']) for r in active]))
        records.append(rec)
        ax.plot([int(r['step']) for r in train][49:], np.convolve(rewards, np.ones(50)/50, mode='valid'), label=f'Seed {seed}')
    ax.set(title=variant, xlabel='Environment steps')
    ax.legend()
axes[0].set_ylabel('Training return (50-episode rolling mean)')
fig.suptitle('Shared agent on Deep Sea 10: training curves, not greedy evaluations')
fig.tight_layout()
fig.savefig(root/'comparison.png', dpi=160)
(root/'comparison.json').write_text(json.dumps(records, indent=2))
lines = ['# Shared-agent Deep Sea comparison', '',
         'All methods use the existing agents.py, envs.py and train_probly.py. Fresh training; no Curling weights.',
         'Environment: deterministic bsuite Deep Sea 10, randomized action mapping seed 42. Budget: 10,000 steps per seed. Gamma: 0.99. Seeds: 7, 17, 27.',
         'DQN results reuse the existing results_deepsea_shared_dqn_01 run. New ensembles use 5 members. UCB switches after step 3,000; beta = 1.', '',
         '| Method | Seed | Final mean return | Final success rate | First positive training episode (step) |',
         '|---|---:|---:|---:|---:|']
for r in records:
    lines.append(f"| {r['method']} | {r['seed']} | {r['mean_reward']:.4f} | {r['success_rate']:.0%} | {r['first_training_success_step']} |")
lines += ['', '## Interpretation limits', '',
          'Evaluation repeats the same deterministic task 30 times per policy. These are not independent maps; use training-seed success counts.',
          'Only three training seeds are included. Results are exploratory, not proof of superiority or generalization.',
          'Matched environment interactions do not imply matched compute: ensembles train five networks and use bootstrap masks.',
          'The DQN branch still uses probly single-member construction, but does not use uncertainty for exploration.',
          'A positive training episode can be caused by exploration and does not establish that the greedy policy has learned.',
          'The figure shows training returns with exploration; only final checkpoints have greedy evaluation.',
          '', '![Training curves](comparison.png)', '']
(root/'COMPARISON.md').write_text('\n'.join(lines), encoding='utf-8')
hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if p.name != 'summarize.py'}
(root/'source_hashes.json').write_text(json.dumps(hashes, indent=2))
print(json.dumps(records, indent=2))
