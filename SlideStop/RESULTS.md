# SlideStop Results: Consolidated Report

Updated: 2026-12-13. Primary analysis: 10 training seeds per method, 12,000 physical shots per run.

## Main finding

Plain DQN has the highest mean net score (1.920). Ensemble + UCB has the highest observed win rate (94.0%), but a lower mean score (1.843). Relative to ensemble epsilon-greedy, UCB improves the observed mean score by 0.043 and wins three additional evaluations out of 300. These small differences do not establish a statistically significant advantage. The experiment demonstrates integration and learning, not a general performance benefit of probly.

## Final evaluation: all ten seeds

Reward is blue score minus grey score, from -3 to +3. A win has reward > 0. Average net score is the primary metric, consistent with the training reward; win rate is supplementary. Evaluation disables both epsilon exploration and the UCB bonus and maximizes mean Q-values.

| Method | Mean net score | SD across seed means | Wins | Win rate | Draws | Losses |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 1.920 | 0.221 | 278/300 | 92.7% | 0 | 22 |
| Ensemble + epsilon-greedy | 1.800 | 0.199 | 279/300 | 93.0% | 0 | 21 |
| Ensemble + UCB | 1.843 | 0.203 | 282/300 | 94.0% | 0 | 18 |

![Ten-seed final evaluation](results_curling_10seeds/comparison_10seeds.png)

Each dot is one independently trained model's mean over 30 shared test layouts. Error bars show sample SD across the ten seed means, not confidence intervals. The 300 evaluations per method are not 300 independent training runs.

DQN scores 576 net points across evaluations, versus 553 for UCB. UCB nevertheless wins four more evaluations. Winning more often and achieving a higher net score are different objectives. Ensemble epsilon-greedy has the smallest observed seed SD; the earlier three-seed claim that UCB had the smallest variability no longer holds.

## Per-seed results

Cells show mean net score / wins out of 30.

| Training seed | DQN | Ensemble + epsilon-greedy | Ensemble + UCB |
|---:|---:|---:|---:|
| 7 | 2.000 / 27 | 1.767 / 28 | 1.567 / 26 |
| 17 | 1.567 / 27 | 1.433 / 25 | 1.767 / 28 |
| 27 | 2.100 / 28 | 1.767 / 28 | 1.767 / 27 |
| 37 | 1.633 / 25 | 1.667 / 27 | 2.067 / 30 |
| 47 | 1.867 / 28 | 1.800 / 27 | 1.967 / 28 |
| 57 | 2.200 / 29 | 2.000 / 28 | 2.167 / 30 |
| 67 | 1.800 / 27 | 1.767 / 28 | 1.600 / 28 |
| 77 | 1.800 / 29 | 2.100 / 29 | 1.767 / 28 |
| 87 | 2.167 / 28 | 1.667 / 29 | 2.033 / 30 |
| 97 | 2.067 / 30 | 2.033 / 30 | 1.733 / 27 |

## Did uncertainty affect decisions?

Across all ten UCB runs, uncertainty changed the chosen action relative to mean-Q greedy selection in 25,456 of 84,000 UCB-phase decisions (30.3%). This verifies behavioral participation, not that those changed decisions were beneficial.

All ensembles have five networks. UCB uses beta = 1 and replaces epsilon-greedy after 3,600 shots. Comparing ensemble UCB with ensemble epsilon-greedy is more informative about the exploration configuration than comparing it only with single-network DQN. The switch also removes epsilon-random actions, so the comparison does not isolate the uncertainty bonus alone.

## Historical budgets (three seeds only)

The following historical figures cover seeds 7, 17 and 27 only. They are retained for context and are not pooled with the ten-seed primary analysis.

| Shots per run | Method | Mean score | Seed SD | Win rate |
|---:|---|---:|---:|---:|
| 1,200 | DQN | 0.967 | 0.788 | 73.3% |
| 1,200 | Ensemble + epsilon-greedy | -0.011 | 0.718 | 50.0% |
| 1,200 | Ensemble + UCB | 0.422 | 0.462 | 63.3% |
| 12,000 | DQN | 1.889 | 0.283 | 91.1% |
| 12,000 | Ensemble + epsilon-greedy | 1.656 | 0.192 | 90.0% |
| 12,000 | Ensemble + UCB | 1.700 | 0.115 | 90.0% |

Both budgets trained from scratch and used budget-dependent exploration schedules. Larger-budget results were better for all three methods, but this comparison changes both the interaction budget and the absolute exploration schedule. Historical 1,200-shot numbers come from the prior RESULTS.md; they were not re-derived from archived raw files during this consolidation. The old report is preserved at results_curling_10seeds/RESULTS_previous.md.

## What this experiment supports

- Trained policies perform better in mean score than the recorded random-policy reference (-0.533 on the same 30 layouts).
- Under this configuration, UCB does not outperform DQN on the primary mean-score metric; its observed win rate is slightly higher.
- UCB slightly outperforms the ensemble epsilon-greedy control in mean score and win rate. No significance claim is made.
- The experiment uses fixed physics, 45 discrete actions, three sequential blue launches and three initially stationary grey pucks. It is not two-agent self-play.
- Ensembles train five networks: equal interaction budgets are not equal model capacity or compute budgets.
- Results cover ten training seeds and 30 shared unseen initial layouts. They do not establish performance across all physical settings or layouts. No formal significance test or confidence interval is reported.
- Training curves include exploratory actions and cannot alone establish when the greedy policy learned. No intermediate greedy evaluations were recorded.

## Data selection and reproducibility

Thirty completed training runs contribute exactly 900 evaluation records. Incomplete attempts are excluded. All selected configs specify 12,000 shots, gamma 1, batch size 64, target update interval 100 and beta 1. Each method uses seeds 7, 17, 27, 37, 47, 57, 67, 77, 87 and 97; evaluation layout IDs match across runs.

| Source folder | Included runs |
|---|---|
| results/ | All methods, seeds 7 / 17 / 27 |
| results_curling_extra_seeds_37_47/ | All methods at seed 37; DQN at seed 47 |
| results_curling_seed47_retry_01/ | Ensemble epsilon-greedy and UCB at seed 47 |
| results_curling_extra_seeds_57_97/ | All methods, seeds 57 / 67 / 77 / 87 / 97 |

Original model checkpoints and logs remain in their source folders. Exact per-run paths and computed statistics are in [the consolidated summary](results_curling_10seeds/summary.json). The old report_results.py is specific to the earlier three-seed experiment; running it would overwrite this consolidated report with outdated coverage.

## Separate Deep Sea reuse experiment

Deep Sea measures a different task and reward and is not included in the SlideStop averages. Its shared-agent comparison remains available in [the Deep Sea report](results_deepsea_shared_probly_20261208/COMPARISON.md).
