# Shared-agent Deep Sea comparison

All methods use the existing agents.py, envs.py and train_probly.py. Fresh training; no Curling weights.
Environment: deterministic bsuite Deep Sea 10, randomized action mapping seed 42. Budget: 10,000 steps per seed. Gamma: 0.99. Seeds: 7, 17, 27.
DQN results reuse the existing results_deepsea_shared_dqn_01 run. New ensembles use 5 members. UCB switches after step 3,000; beta = 1.

| Method | Seed | Final mean return | Final success rate | First positive training episode (step) |
|---|---:|---:|---:|---:|
| dqn | 7 | 0.9900 | 100% | 1180 |
| dqn | 17 | 0.0000 | 0% | None |
| dqn | 27 | 0.0000 | 0% | None |
| ens_eps | 7 | 0.9900 | 100% | 610 |
| ens_eps | 17 | 0.9900 | 100% | 2870 |
| ens_eps | 27 | 0.9900 | 100% | 2180 |
| ens_ucb | 7 | 0.9900 | 100% | 610 |
| ens_ucb | 17 | 0.9900 | 100% | 2870 |
| ens_ucb | 27 | 0.9900 | 100% | 2180 |

## Interpretation limits

Evaluation repeats the same deterministic task 30 times per policy. These are not independent maps; use training-seed success counts.
Only three training seeds are included. Results are exploratory, not proof of superiority or generalization.
Matched environment interactions do not imply matched compute: ensembles train five networks and use bootstrap masks.
The DQN branch still uses probly single-member construction, but does not use uncertainty for exploration.
A positive training episode can be caused by exploration and does not establish that the greedy policy has learned.
The figure shows training returns with exploration; only final checkpoints have greedy evaluation.

![Training curves](comparison.png)
## Observed outcome

DQN solved 1/3 training seeds; ensemble epsilon-greedy and ensemble UCB each solved 3/3. Their final mean returns were 0.33, 0.99 and 0.99 respectively. This verifies execution and learning through the shared agent/environment interface, but does not demonstrate an additional UCB benefit over the ensemble control.

UCB changed the action relative to mean-Q greedy selection on 0, 69 and 6 of 7,000 UCB steps for seeds 7, 17 and 27. All first positive training episodes occurred before the UCB switch, during the shared epsilon-greedy phase. Higher UCB-phase training returns must not be interpreted as faster learning: UCB also removes epsilon-random actions after the switch.
