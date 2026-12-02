# 3v3 probly Training Results

Each method was trained with 3 independent seeds (7, 17, 27), using 1,200 physical shots per run. Each model was evaluated on the same 30 unseen initial layouts using greedy action selection based on mean Q-values. The UCB bonus was used only for exploration during training.

| Method | Mean scores for seeds 7 / 17 / 27 | Overall mean | Standard deviation across training seeds | Win rate |
|---|---|---:|---:|---:|
| dqn | 1.300 / 1.533 / 0.067 | 0.967 | 0.788 | 73.3% |
| ens_eps | -0.067 / -0.700 / 0.733 | -0.011 | 0.718 | 50.0% |
| ens_ucb | 0.933 / 0.300 / 0.033 | 0.422 | 0.462 | 63.3% |

Random policy using the same 45 actions: mean score -0.533 (30 test layouts, counted only once).

Mean score differences in this experiment: UCB - Ensemble/epsilon = +0.433; UCB - plain DQN = -0.544. These are descriptive results from a small sample, not conclusions about statistical significance.

UCB action audit: of 2520 UCB decisions, 1373 selected an action different from the mean-Q argmax (54.5%). This demonstrates that uncertainty changed behavior; it does not establish that these changes improved performance.

![Training and evaluation](results/comparison.png)

![Uncertainty in action selection](results/uncertainty.png)

## Interpretation and limitations

- Reward is the blue score minus the grey score, ranging from -3 to +3. A win is defined as a final reward > 0.
- Each method has only 3 independent training runs. The 30 shared test scenarios support paired comparisons; they are not 30 independent training repetitions and do not by themselves establish statistical significance.
- Training curves include exploration and are not directly equivalent to greedy evaluation scores.
- The environment consists of three actively launched blue pucks and three grey pucks initially at rest. It is not two-agent self-play. Physics parameters are fixed, while grey starting layouts are randomized.
- The ensemble has 5 members, so its neural-network computation cost exceeds that of a single-network DQN despite equal environment interaction budgets. Timings from concurrent runs are not a strict equal-compute benchmark.
- The 45 discrete actions introduce control quantization error. This experiment does not demonstrate an advantage over continuous-action PPO.
- This is a pilot experiment without randomized prior functions or hyperparameter search. Any apparent advantage requires confirmation with more independent seeds and longer training.

## Files

- `results/summary.json`: machine-readable summary.
- `results/evaluation_all.csv`: 270 individual evaluation episode records.
- `results/batch_*/<variant>_seed*/model.pt`: 9 trained model checkpoints.
- `training.csv`, `evaluation.csv`, and `config.json` in each run directory: training records, evaluation records, and configuration.
- `decisions.csv` in each UCB run directory: selected actions, mean Q-values, uncertainty, and whether UCB changed the greedy action.