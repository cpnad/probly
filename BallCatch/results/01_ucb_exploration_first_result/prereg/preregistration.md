# Pre-registration: Step 3, DQN vs Probly ensemble vs Probly UCB (BallCatch360)

Frozen on 2026-12-18 before any Step 3 training run or test rollout. Root folder: `experiments/step3_comparison/20261218-220236/`. Branch: `step2-fixes`, working tree, uncommitted, with base commit 8b4c673.

The vendored `probly_rl` is unchanged against that commit. Its SHA-256 hashes, and those of all code and data used, are listed in section 10.

## 1. Question and hypotheses

**Question.** Does Probly improve the BallCatch360 robot when it is used inside the team's RL pipeline?

| | Comparison | Question |
|---|---|---|
| **H1** (primary) | B − A | Does a Probly-built ensemble (`probly.method.ensemble.ensemble` with randomized priors) catch better than a single DQN? |
| **H2** (primary) | C − B | Does the pipeline's UCB action selection, which uses Probly's σ, beat ε-greedy on the same ensemble? |
| Secondary | C − D | Is any UCB advantage due to σ, or only to dropping ε's random actions? |

## 2. Arms

**Settings shared by all arms.** All arms use `ballcatch360.learner.make_agent(arm, …)` with the named config `ballcatch_original` (Step 2 report, section 6):

| Setting | Value |
|---|---|
| Discount γ | 0.985 |
| Target value | vanilla DQN (`double_dqn=False`) |
| Target network | hard copy every 450 gradient updates (`target_update_steps=450`; the library counts environment steps) |
| Updates | `train_every=1`, `updates_per_step=1` |
| Warm-up | 600 transitions |
| Optimizer | Adam, learning rate 5e-4 |
| Loss | Huber (SmoothL1) |
| Batch | 64 |
| Replay | 100k transitions, uniform with replacement |
| Gradient clipping | none |
| Network | 30-64-64-7 ReLU per member |
| Returns | one-step; time-limit truncation bootstraps |
| Bootstrap mask | `mask_prob=1.0` |

**Environment, shared by all arms:**
- Movement-aware timing: the original `timing.py`, hash-checked by `bc`.
- `cup_geometry="fixed"`: the wrist capsule is `fromto="0 0 0 0 0 .040"`.
- Training episodes come from the Step 2 mixed pool: 10,000 releases, 5,000 standard and 5,000 challenge.
- Each training episode draws a release uniformly from the pool and its physics from `sample_physics`, via `PoolStreamEnv` with `default_rng([20261218_21, seed, episode])`.

| Arm | Members K | Prior | Action rule during training |
|---|---:|---|---|
| A | 1 | none (`prior_scale=0`) | ε-greedy, ε = max(0.06, 0.99987^updates) |
| B | 3, built with `probly.method.ensemble.ensemble(base, num_members=3, reset_params=True)` | randomized prior on every member, scale 3.0 (the library default), never trained | ε-greedy on the mean Q, same ε schedule |
| C | 3, same construction as B | same as B | `explore="ucb"` as shipped: argmax of (mean + 2.0·σ), σ = population std over members; no ε, no schedule |
| D | 3, same construction as B | same as B | ε = 0 throughout: always argmax of the mean Q, no σ bonus |

All members have their own target networks.

**Evaluation, for every arm:** greedy on the mean Q of the members.

## 3. Seeds and pairing

- 10 seeds per arm: 620001–620010, giving 40 runs.
- The seed sets the agent's initialization and RNG (`UncertaintyDQN(seed=…)`) and the training stream key. Every arm with the same seed therefore gets the same sequence of training scenarios and physics.
- All comparisons are paired by seed.
- These seeds are disjoint from every seed used so far: the smoke runs used 610001, and the calibration jobs used 700001–700010 in a scratch folder.

## 4. Budget and final model

- 150,000 transitions per run.
- The final model is the network at 150,000 transitions, saved with its sha256. No other checkpoint is kept or selected.
- No budget extension, no tuning and no seed replacement.
- **Crashes:** if a run exits with a software error, it is rerun once with the same seed. The failed attempt is kept and reported. A run that trains badly still counts.
- **Missing runs:** if a run fails twice, its seed is dropped only from comparisons involving that arm. Paired analyses use the seeds available in both arms, and this is reported as a deviation.

## 5. Learning curves (secondary use only)

Every 15,000 transitions (10 points), each run is evaluated greedily on mean Q on **dev-200**: the `dev_existing` and `dev_pilot` manifests of D1 Phase 1, 100 ID + 100 OOD, with the same scenario seeds for every run. Each point also logs:
- per-member max and mean Q, on the evaluation states and on 5,000 replay states;
- a finite-parameter check;
- wall-clock and CPU time.

Curves are never used to select anything.

## 6. Test set (frozen; selected but not rolled out)

**Selection rule:** from `experiments/d1_failure_monitoring/20261218-143630/phase1/manifest_test.json`, in manifest order (ascending `case` within each group), take:
- the first 500 `nominal` (cases 0–499) and the first 500 `familiar` (cases 0–499): **1,000 ID**;
- the first 1,000 `unseen` (cases 0–999): **1,000 OOD**.

Even cases are standard throws and odd cases challenge throws, so every group is exactly 50:50.

The ordered IDs are in `prereg/test_subset.json`.

| Item | Value |
|---|---|
| Ordered-ID sha256 | `a3c18b7fa31a183af1b5c40ebfc5cc652ec443046673e9cd007abf00fa14ee01` |
| Manifest sha256 | `2ea526cb90503d9ad8026d60ddc572d3f4d649f1a5349f8b4c1129c1c03d07f9` |

**Rollout:** every final model is evaluated greedily on mean Q on the same 2,000 scenarios, each with its manifest release, physics and episode seed (common random numbers), using the same environment as in training (`cup_geometry="fixed"`, movement-aware timing).

The evaluation code (`test_eval.py`) runs only if `preregistration.md` matches its frozen hash and a `CONFIRMED` marker exists. The marker is written only after the user's explicit confirmation.

## 7. Primary analysis

**Metric:** per seed, the overall test catch rate (ID + OOD pooled, 2,000 scenarios) of the 150k model, in percent.

**Comparisons:**
- H1 = B − A and H2 = C − B: the mean paired difference over seeds, in percentage points.
- Paired t intervals with df = n − 1 = 9, at the 97.5% level (Bonferroni over the two primaries), t = 2.6850.

**Minimal useful effect:** +2.0 pp.

**Verdicts:** the rules below are applied in this order, and the first one that holds is the verdict.

| Verdict | Rule |
|---|---|
| SUPPORTED | CI lower bound > 0 and point estimate ≥ 2.0 |
| POSITIVE, BELOW USEFUL | CI lower bound > 0 and point estimate < 2.0 |
| HARMFUL | CI upper bound < 0 |
| NO USEFUL GAIN | CI upper bound < 2.0 |
| INSUFFICIENT EVIDENCE | anything else |

## 8. Secondary analysis (descriptive; 95% paired t intervals, t = 2.2622, unadjusted)

**Comparisons:** C − D, D − B, C − A and D − A on the overall rate.

**Breakdowns:**
- Every comparison, primary and secondary, is also split into ID and OOD test rates.
- Feasible-throw catch rate: privileged margin ≥ 0 from the manifest; overall, ID and OOD.
- Sample efficiency: the learning-curve area, defined as the mean of the 10 dev-200 overall catch rates (15k, 30k, …, 150k) of each run, compared pairwise.

**Flattening:** per run, the mean dev-200 catch over the last two points (135k, 150k) minus the mean over the two before (105k, 120k), averaged per arm with a 95% t interval. This is descriptive: an interval containing 0 is read as "flattened"; an interval above 0 is read as "still rising".

**Also reported:**
- per-seed results;
- runs whose overall test catch rate is below 50%, per arm;
- runs with NaN, and the maximum Q per arm;
- crashes and reruns;
- wall-clock training time and CPU time per arm, plus dev and test evaluation time. These are measured with 10 jobs in parallel on one machine (6 performance + 6 efficiency cores), interleaved by seed. The times are descriptive and depend on the machine.

## 9. Reporting commitment

- The result is reported whatever the outcome, including null, harmful and insufficient-evidence verdicts.
- Every deviation from this document is listed in `report.md` and `step3_summary.md`.
- The analysis is `analyze.py` as frozen here. Any additional analysis is labelled exploratory.
- `dashboard.html` is presentation only and computes no new statistics.

## 10. Frozen artefacts (sha256)

| File | sha256 |
|---|---|
| `ballcatch360/learner.py` | `fe04d668d0c8531fabaeccd62389230da3974fd80304e54044473198ef1b009f` |
| `ballcatch360/evaluation.py` | `52b77c07717f826e0715aaa02bab1f8a8ae9bd487effd429f756d4a1c6115615` |
| `ballcatch360/environment/ball_catching.py` | `1c437030aab620a7f3b6f5fb321ca3808eb38cb198983db561af9fb7fdb5da0d` |
| `ballcatch360/environment/physics_randomization.py` | `905c7a69668858bce84b76ea81a6c1a174f3d4533bde35aca61716724a020ce4` |
| `ballcatch360/environment/arm.xml` | `778c5320a0924d425f30d17e1a101dc7d0225cc347e2fc12903750cc8787e46f` |
| `experiments/step2_fixes/common.py` | `78fb77f81761233703d8c63d2e903ffdc68ae0b92988995a692a15d85835b9ec` |
| `experiments/d1_failure_monitoring/bc.py` | `92ddb9675c796aae32efc9dc9aa908c0acaa42eb9bd6ab4f540e9a30efb04704` |
| `experiments/step3_comparison/run.py` | `af2c78caa26f42474dedb72eb6386ede52128b89fda9bd03583557de416454a8` |
| `experiments/step3_comparison/select_test.py` | `1795deb4fe85e4595f56fbb3d5d1e7fa1dc043a8e52759dbbf2d32a7040bdd98` |
| `experiments/step3_comparison/test_eval.py` | `8400ff841245ab5e9f9cbd177178c794b2884bf18274c5158ffbccb8df5bee07` |
| `experiments/step3_comparison/analyze.py` | `72af6bbb1cfe21acdb3bcc83870496375b0077660eb33ba0a07b3973dada24ee` |
| `experiments/step3_comparison/orchestrate.py` | `ee993b6bbecfb4164cc76dea5fd787595e21b783762c8bee92b7da6f768aad04` |
| `experiments/step2_fixes/20261218-214842/pool/pool_mixed_20261218.npz` | `5377d6673b86fc863427e532f5da778599c16f3438c8076a79dd7f46164d964f` |
| `experiments/step3_comparison/20261218-220236/prereg/test_subset.json` | `5ee8ee1193b34337eb276c0115353c22f90bf5997bb91ca78dd9472840b94ff7` |
| `uv.lock` | `b75397fda6f9b1898a03853294d394dedb023733588038431fb76d4c9acc824a` |


**Execution:**
- Training: `python orchestrate.py train experiments/step3_comparison/20261218-220236 --workers 10`.
- Then, after confirmation, testing: `python orchestrate.py test … --workers 10`.
- Then: `analyze.py`.

**Runtime estimate** (from a 10-way parallel calibration of 6k-transition jobs: K=3 ≈ 2.35 ms and K=1 ≈ 1.15 ms per transition, dev-200 evaluation ≈ 2.7 s):

| Phase | Estimate |
|---|---|
| Training, per run | A ≈ 200 s; B, D ≈ 380 s; C ≈ 405 s (including 10 dev-200 evaluations) |
| Training, total | ≈ 13,700 job-seconds / 10 workers ≈ 25 min wall clock |
| Test | 40 × ≈ 27 s ≈ 2 min |
| **Overall** | **≈ 30 min** |
