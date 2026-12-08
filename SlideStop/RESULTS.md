# SlideStop Training Results at Two Training Budgets

## Overview

This report compares the original 1,200-shot experiment with the new 12,000-shot experiment. Each budget includes three methods and three training seeds (7, 17, 27). Each trained agent was evaluated on the same 30 unseen initial layouts using greedy action selection based on mean Q-values. The UCB bonus was used only during training.

All three methods achieved higher evaluation scores with the larger budget. Plain DQN had the highest mean score at both budgets. Ensemble + UCB outperformed Ensemble + epsilon-greedy in mean score at both budgets, but did not outperform plain DQN. UCB also had the lowest observed variability across training seeds; three seeds are insufficient to establish a general stability advantage.

## Evaluation Results

Reward is the blue score minus the grey score, ranging from -3 to +3. A win is a final reward greater than zero. Standard deviation is computed across the three training seeds' evaluation means, not across individual test episodes.

| Physical shots per run | Method | Mean score | SD across training seeds | Win rate | Seed means: 7 / 17 / 27 |
|---|---|---:|---:|---:|---|
| 1,200 | DQN | 0.967 | 0.788 | 73.3% | 1.300 / 1.533 / 0.067 |
| 1,200 | Ensemble + epsilon-greedy | -0.011 | 0.718 | 50.0% | -0.067 / -0.700 / 0.733 |
| 1,200 | Ensemble + UCB | 0.422 | 0.462 | 63.3% | 0.933 / 0.300 / 0.033 |
| 12,000 | DQN | 1.889 | 0.283 | 91.1% | 2.000 / 1.567 / 2.100 |
| 12,000 | Ensemble + epsilon-greedy | 1.656 | 0.192 | 90.0% | 1.767 / 1.433 / 1.767 |
| 12,000 | Ensemble + UCB | 1.700 | 0.115 | 90.0% | 1.567 / 1.767 / 1.767 |

The random-policy reference score was -0.533 on the same 30 test layouts, using the same 45 discrete actions.

## Changes with the Larger Budget

| Method | Change in mean score | Change in win rate |
|---|---:|---:|
| DQN | +0.922 | +17.8 percentage points |
| Ensemble + epsilon-greedy | +1.667 | +40.0 percentage points |
| Ensemble + UCB | +1.278 | +26.7 percentage points |

The mean-score gap between UCB and plain DQN narrowed from 0.544 to 0.189. UCB's advantage over Ensemble + epsilon-greedy narrowed from 0.433 to 0.044; their win rates were equal at the larger budget. These are descriptive comparisons, not claims of statistical significance.

## Original Experiment with 1,200 Shots

### Training Curves and Final Evaluation

![Training curves and evaluation at 1200 shots](backup_20261203_153529/results/comparison.png)

Left: training returns smoothed over 20 completed episodes. Each line represents one training seed; colors distinguish methods. The horizontal axis counts physical shots. Right: final greedy evaluation means, with individual training-seed means shown as dots. Training returns include exploratory actions and should not be equated with greedy evaluation performance.

### Uncertainty and Action Selection

![UCB uncertainty and action selection at 1200 shots](backup_20261203_153529/results/uncertainty.png)

Left: a 50-shot moving average of the Q-value standard deviation for selected actions. Right: a moving average of how often the selected action differed from the mean-Q argmax. The dashed line marks the start of UCB exploration.

Across the three seeds, UCB changed the mean-Q greedy action in 1,373 of 2,520 UCB decisions (54.5%). This shows that uncertainty affected behavior, not that every changed action improved performance.

## New Experiment with 12,000 Shots

### Training Curves and Final Evaluation

![Training curves and evaluation at 12000 shots](results/comparison.png)

The panels use the same definitions as the original experiment. Training returns improve over the run, but remain variable. The final greedy evaluation ranks plain DQN first by mean score, followed by Ensemble + UCB and Ensemble + epsilon-greedy.

These curves describe a new training run from scratch. They are not a continuation of the earlier 1,200-shot curves.

### Uncertainty and Action Selection

![UCB uncertainty and action selection at 12000 shots](results/uncertainty.png)

Across the three seeds, UCB changed the mean-Q greedy action in 7,859 of 25,200 UCB decisions (31.2%). The measured disagreement among networks generally declines over training, with fluctuations. Neither reduced disagreement nor changed actions alone establishes better uncertainty calibration or better decisions.

## Experimental Setup and Limitations

- All methods use the same 45 discrete actions and the same environment-interaction budget within each experiment. Each ensemble has five networks, so this is not an equal-compute comparison with single-network DQN.
- Evaluation disables random exploration and the UCB bonus. Actions maximize the mean Q-value; for plain DQN, this is its single network's Q-value.
- Both budget settings were trained from scratch. They are not two checkpoints of one continuous run and should not be joined into a single learning curve.
- Exploration schedules scale with the total training budget. Epsilon decreases from approximately 1 to 0.1 over the first 60% of training. In the UCB variant, UCB replaces epsilon-greedy after 30% of training: after 360 shots in the original experiment and 3,600 shots in the new experiment. The comparison therefore changes both the budget and the absolute exploration schedule.
- Each setting has only three independent training seeds. The 30 shared test scenarios allow paired comparisons but do not constitute 30 independent training repetitions. No statistical significance test is reported here.
- The environment has three actively launched blue pucks and three grey pucks initially at rest. It is not two-agent self-play. Physics parameters are fixed, while grey starting layouts are randomized.
- The discrete action grid introduces control quantization error. This experiment does not demonstrate an advantage over continuous-action PPO.
- This pilot experiment uses neither randomized prior functions nor systematic hyperparameter search. Its results describe these specific algorithm configurations, not the general value of the probly library.
- The reporting script hardcodes a 1,200-shot description. The new experiment's actual 12,000-shot budget was verified using all nine config.json files and completed training records.

## Conclusion

Increasing the budget from 1,200 to 12,000 physical shots was associated with higher mean evaluation scores and win rates for all methods, along with lower variability across training seeds. Plain DQN achieved the highest mean evaluation score at both budgets. Ensemble + UCB had a positive but smaller advantage over Ensemble + epsilon-greedy at the larger budget and did not outperform plain DQN. Its lower observed seed-to-seed variability warrants further investigation, but the small number of seeds and budget-dependent exploration schedules limit stronger conclusions.

## Files and Reproducibility

Paths below are relative to the SlideStop directory:

- Original data: `backup_20261203_153529/results/`.
- New data: `results/`.
- Each directory's `summary.json` contains aggregate results, and `evaluation_all.csv` contains individual evaluation records.
- Each `batch_*/<variant>_seed*/` directory contains `model.pt`, `config.json`, `training.csv`, and `evaluation.csv`.
- UCB run directories also contain `decisions.csv`, which records selected actions, mean Q-values, uncertainty, and whether UCB changed the mean-Q greedy action.
- This report references the existing original and new plots directly. Keep the backup directory alongside `results` so the original figures remain available.

Open this RESULTS.md in VS Code and press Ctrl+Shift+V to preview the report with its figures.
