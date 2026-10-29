# Step 3: Does Probly improve BallCatch360 inside the team's RL pipeline?

Pre-registered comparison. The pre-registration is `prereg/preregistration.md`, sha256 `dbeeb111…281762`. It was frozen at 21:07:03Z, before any Step 3 run, and confirmed by the user at 21:08:49Z. All times are UTC on 2026-12-18.

## Question and design

- **H1 (B − A):** does a Probly-built ensemble catch better than a single DQN? The ensemble is `probly.method.ensemble.ensemble`, K = 3, with randomized priors at scale 3.0.
- **H2 (C − B):** does the pipeline's UCB action rule, argmax(mean + 2·σ) with σ from Probly, beat ε-greedy on the same ensemble?
- **Secondary (C − D):** is a UCB gain due to σ, or only to dropping ε's random actions? Arm D is the same ensemble acting greedily on the mean Q during training.

**Shared setup.** All arms use the same learner settings (`ballcatch_original`): γ 0.985, vanilla target, a hard target sync every 450 updates, 1 update per transition, warm-up 600, Adam 5e-4, batch 64, replay 100k and no clipping. They also share:
- the fixed cup geometry (`.040`);
- the mixed training pool (50:50 standard:challenge);
- movement-aware timing.

**Runs.** 10 seeds per arm (620001–620010). Each seed gives every arm the same training stream, so all comparisons are paired by seed.
- 150k transitions per run; the final model is the one at 150k, with no checkpoint selection.

**Test.** 2,000 scenarios from the fresh D1 test manifest: 500 nominal + 500 familiar (ID) and 1,000 unseen physics (OOD), each 50:50 standard:challenge. Every model was evaluated greedily on mean Q with the same scenario seeds.

**Primary analysis.** The paired difference in overall catch rate, with a 97.5% paired t interval (df 9; Bonferroni over the two primaries). The minimal useful effect is +2.0 pp.

## Verdicts

| | Estimate (overall, pp) | 97.5% CI | Verdict |
|---|---:|---|---|
| **H1: B − A** (ensemble vs DQN) | **+0.72** | [−1.83, +3.28] | **INSUFFICIENT EVIDENCE** |
| **H2: C − B** (UCB vs ε-greedy) | **+3.18** | [+0.88, +5.48] | **SUPPORTED** |

- **H1:** the interval contains both 0 and +2 pp, so the data rule out neither no gain nor a useful one. Per seed, B − A ranges from −3.4 to +6.1 pp.
- **H2:** the lower bound is above 0 and the estimate is above +2 pp. Breakdown (95% CIs): ID +2.46 [+1.42, +3.50]; OOD +3.90 [+0.87, +6.93]. C beat B in 9 of 10 seeds.

## Secondary results (descriptive; 95% paired t, unadjusted)

**Test catch rate per arm** (mean over 10 seeds, %):

| Arm | Overall | ID | OOD | Overall, feasible only (margin ≥ 0) |
|---|---:|---:|---:|---:|
| A · DQN | 90.33 | 94.70 | 85.95 | 91.57 |
| B · ensemble, ε-greedy | 91.05 | 95.67 | 86.43 | 92.55 |
| C · ensemble, UCB | **94.23** | **98.13** | **90.33** | **95.31** |
| D · ensemble, greedy (no ε) | 87.56 | 94.07 | 81.05 | 88.77 |

**Paired differences, overall** (pp):

| Comparison | Overall | ID | OOD |
|---|---|---|---|
| C − D | +6.67 [+3.63, +9.71] | +4.06 [+2.47, +5.65] | +9.28 [+4.47, +14.09] |
| D − B | −3.49 [−7.75, +0.77] | | |
| C − A | +3.90 [+2.57, +5.24] | | |
| D − A | −2.76 [−5.96, +0.43] | | OOD −4.90 [−9.78, −0.02] |

**Answer to the secondary question.** UCB's advantage comes from σ, not from dropping ε. The greedy ensemble without ε (D) was no better than ε-greedy (B), and possibly worse. UCB beat it by 6.7 pp, most of all on OOD.

**Feasible throws only.** The ordering and conclusions are the same: H2 +2.76 [+0.81, +4.71]; H1 +0.98 [−1.10, +3.06].

**Sample efficiency**, as the mean dev-200 catch over the 10 checkpoints: A 78.6, B 80.8, C 84.5, D 75.8.
- C − B +3.72 [+1.12, +6.32]; B − A +2.19 [−1.49, +5.88].
- C learned fastest: 55.8% dev-200 at 15k, against 38.8–42.2% for the other arms.

**Flattening** (the 135k/150k checkpoints minus the 105k/120k ones). Every arm's interval contains 0, so all are flat by 150k: A −0.15 [−2.36, +2.06], B −1.80 [−5.05, +1.45], C −0.07 [−1.46, +1.31], D +1.00 [−1.78, +3.78].

**Robustness:**
- 0 runs ended below 50%; the lowest was D seed 620010 at 77.4%.
- There were 0 NaNs.
- Max Q over visited states per arm: A 19.2, B 29.4, C 16.5, D 46.7.
- Three runs exceeded the Step 2 stability limit of Q ≤ 25: B 620008 (29.4), D 620006 (25.1) and D 620010 (46.7). The last is also the weakest run. This was not a pre-registered criterion; the runs count as trained.

**Compute.** Training wall clock per run (10 jobs in parallel on 6 performance + 6 efficiency cores):

| Arm | Training per run | Test evaluation |
|---|---:|---:|
| A | 165 s | 28 s |
| B | 340 s | 34 s |
| C | 371 s | 33 s |
| D | 338 s | 34 s |

CPU time is within 1% of wall clock. An ensemble costs about 2.1× a single DQN, and C costs about 2.2× A.

## Limitations

- **Scope:** one environment, one learner setting and one prior scale (3.0), all library defaults. UCB's β = 2 was not tuned. The shared learner settings are the original single-DQN values, which may favour neither arm or either; I did not test this.
- **What the intervals cover:** seed-to-seed variation over 10 seeds, with the 2,000 test scenarios held fixed. Variation from drawing other scenarios is not included, and generalization to other throw sets is untested.
- **OOD:** means one physics shift (D1 "unseen": higher restitution and friction, more noise and disturbance), not every kind of shift.
- **H1 is inconclusive, not negative:** a gain of up to about 3 pp from the ensemble alone stays possible.
- **Overestimation:** a few ensemble runs, mostly arm D, which has no exploration, overestimated Q (max up to 46.7 against a return bound of about 17).
- **Timing:** wall-clock figures depend on the machine and its load.

## Deviations from the pre-registration

1. **Test evaluation crashed.** The first test phase (21:34:18–21:34:51Z) crashed in all 40 jobs on a software error. The test manifest's `privileged_margin_s` is deliberately None: D1 did not compute anything on test before rollout (`phase01_scenarios.py:127`). The evaluation called `float(None)`.
   - The orchestrator reran each job once, automatically, and each attempt failed the same way.
   - Every attempt had rolled out only the first test scenario before crashing; no result was written or seen.
   - Logs are kept in `logs/test_round1_failed/` and `jobs_test_round1_failed.json`.
2. **Margins computed after the freeze.** I changed `test_eval.py` to fill missing margins with `bc.privileged_margin(release)`, the same function D1 used for the dev margins. I checked that it reproduces the stored dev values exactly.
   - The new file hash is `3d27243c…82ea` (`prereg/deviation1_test_eval.sha256`).
   - The whole test phase was then run once more (21:35:30–21:38:01Z): a third attempt per job, against the "rerun once" rule.
   - This affects only the secondary feasible-throw metric. Models, scenarios, the primary metric and the analysis rules are unchanged.
3. **Max Q column.** `analyze.py`'s per-arm `max_q` field is the mean of the runs' maxima. The maxima quoted here come from the per-run values in `results.json`, so no new statistic was computed.
4. **Phase 3a, before the freeze:** the Step 2 scripts were pointed at the `"fixed_045"` geometry name so that Step 2 stays reproducible.

No training run crashed or was rerun. Nothing was tuned, extended, selected or replaced.

**Files.**
- **Pre-registration:** `prereg/` (pre-registration, hash, test subset, CONFIRMED marker).
- **Training:** `runs/arm_*_seed_*/log.json` (curves, Q statistics, timing, final model hash) and `final_members.pt`.
- **Test:** `test/*.json` and `test_rows.parquet`.
- **Results:** `results.json` and `dashboard.html`.
- **Job records:** `jobs.json`.
