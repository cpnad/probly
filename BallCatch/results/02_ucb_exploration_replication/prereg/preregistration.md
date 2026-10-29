# Pre-registration: own implementation on core Probly, replication of Step 3 (BallCatch360)

Frozen before any main run and before any test rollout. Output root: `experiments/own_replication/20261219-113914/`. Branch `own-impl`. All times UTC.

## 1. Question

Does the Step 3 result replicate with an independent implementation on fresh test throws? The Step 3 result was H2: UCB with Probly σ beats ε-greedy on the same ensemble, C − B = +3.18 pp [97.5% CI +0.88, +5.48], SUPPORTED.

**Reading of the replication** (fixed in advance), from the primary verdict in §6:
- SUPPORTED: replicated;
- POSITIVE, BELOW USEFUL: the direction replicated, the useful size did not;
- any other verdict: not replicated.

## 2. Implementation

- **Agent:** `ballcatch360/own/`, written from scratch.
- **Allowed imports:** core Probly only, for the ensemble (`probly.method.ensemble.ensemble`, `reset_params=True`) and for σ (`TorchSample` + `SecondOrderVarianceDecomposition`, √epistemic, population, ddof 0).
- **Forbidden imports:** no import of `probly_rl`, `probly_contrib` or `vendor/`. This is enforced by two import-guard tests; `tests/own` passes 34/34.
- **Experiment wiring:** `experiments/own_replication/run.py` connects the user's environment code: the `PoolStreamEnv` stream, the dev scenarios and the greedy evaluation in `experiments/step2_fixes/common.py`, with `rollout_ensemble` in `ballcatch360/failure_monitor/collect.py`.
- **Shared settings, all arms:**
  - network 30-64-64-7 ReLU;
  - γ 0.985; Adam, lr 5e-4, over all trainable member parameters; batch 64; uniform replay of 100k, sampled with replacement;
  - per-member Huber TD loss against each member's own target, r + γ(1 − terminated)·max Q_target_k(s′); truncation bootstraps;
  - warm-up 600 transitions, then 1 update per transition (149,401 updates in 150k); no gradient clipping;
  - hard target sync every 450 gradient updates;
  - cup geometry `fixed` (.040), movement-aware timing, Step 2 mixed pool (50:50 standard:challenge).

## 3. Arms

| Arm | Members | Prior | Training action rule |
|---|---|---|---|
| A | K = 1 | none | ε-greedy |
| B | K = 3 | randomized priors, scale 3.0, frozen | ε-greedy on μ |
| C | K = 3 | as B | UCB argmax(μ + 2.0·σ), no ε |
| D | K = 3 | as B | greedy on μ, no ε |

- ε = max(0.06, 0.99987^updates).
- Evaluation is greedy on μ for every arm.
- Nothing is tuned; all values are as in Step 3.

## 4. Seeds, budget, runs

- **Seeds:** 630001–630010 for every arm, paired by seed. A given seed means the same throw stream for every arm (`PoolStreamEnv` key = seed, episode i reset with seed·100000 + i) and the same `torch.manual_seed` before the members are built.
- **Budget:** 150k transitions per run. The model used for testing is the final model at 150k. No checkpoint selection, no tuning, no budget extension, no seed replacement.
- **Dev-200 curves** every 15k (dev_existing + dev_pilot: 100 ID + 100 OOD). Secondary use only.
- **Execution:** strictly sequential, seed by seed (A, B, C, D for 630001, then 630002, …). `torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`, `nice -n 10`, under `caffeinate -i`. Logs are resumable: a finished run is skipped, and an interrupted one is moved aside and restarted from scratch.
- **Crash rule (as in Step 3):** a run that exits with a software error is rerun once with the same seed. The failed attempt is kept and reported.
- **Missing runs:** if a run fails twice, that seed is dropped only from comparisons involving that arm, and this is reported as a deviation.
- **A run that trains badly still counts.**

## 5. Fresh test set (generated; not rolled out before this freeze)

- **Generation:** the same generator as D1 (`bc.scenario_rows` → `ballcatch360.scenarios.scenarios(1000, 2026121901)`), keeping nominal cases 0–499, familiar 0–499 and unseen 0–999. That gives 1,000 ID + 1,000 OOD, with standard:challenge 1:1 in every group.
- **Disjointness:** none of the throws overlaps, by release hash or by full scenario hash, with:
  - both training pools;
  - the dev manifests (existing, pilot, extension);
  - the D1 test sets (D1 test manifest, old_test, D1 run-1 test);
  - the Step 3 test subset;
  - the older evaluation sets.
- **Margins:** the privileged margins were computed at generation with D1's dev function. They are a static property of each throw; no policy is involved.
- **Rollout:** every final model is evaluated once on all 2,000 throws, greedy on μ, with common random numbers (each throw has a fixed release, physics and episode seed).
- **Gate:** `run.py test` and `run.py main` refuse to run unless the hash of this file matches and the user's `CONFIRMED` marker exists.

## 6. Primary analysis (one hypothesis)

**H2 = C − B** on the overall test catch rate, in pp.
- The per-seed difference is C minus B on the same seed. The estimate is the mean over 10 seeds, with a **95% paired t interval** (df 9, t = 2.262157).
- The minimal useful effect is **2.0 pp**.
- **Verdict rules,** applied in order (the same as Step 3, from `experiments/step3_comparison/analyze.py`):
  1. **SUPPORTED** if lo > 0 and the estimate ≥ 2.0;
  2. **POSITIVE, BELOW USEFUL** if lo > 0 and the estimate < 2.0;
  3. **HARMFUL** if hi < 0;
  4. **NO USEFUL GAIN** if hi < 2.0;
  5. otherwise **INSUFFICIENT EVIDENCE**.

## 7. Secondary analysis (descriptive; 95% paired t, unadjusted)

- **Comparisons:** C − A, C − D and B − A on overall, ID and OOD test catch.
- **Split metrics,** for H2 and every secondary comparison:
  - the ID / OOD splits;
  - the feasible-throw catch rate (privileged margin ≥ 0), overall, ID and OOD;
  - the learning-curve area: the mean of the 10 dev-200 points (15k … 150k).
- **Flattening:** per run, the mean dev-200 at 135k/150k minus the mean at 105k/120k, averaged per arm with a 95% t interval. Reading: containing 0 = flattened; above 0 = still rising; below 0 = declining.
- **Also reported:** the per-arm mean overall / ID / OOD; max Q per run; runs below 50%; non-finite values; wall-clock and CPU time; the comparison with Step 3's H2.

## 8. Stability reading (decided before the freeze)

- **Definition, accepted by the user after the parity check:** a run is stable if it has no NaN and max Q ≤ 25 at the final checkpoint, and Q is not stuck high.
- **Why it was needed:** in parity, B 630101 reached max Q 37.2 at 15k, then 11.2 at 30k and ≤ 14.5 for the rest of the run. Under this reading, parity passed: means A 90.50 / B 87.67 / C 90.67 against Step 3's 90.25 / 91.40 / 93.05, all within ±5 pp.
- **Use:** stability is reported for every main run and is **not** an exclusion criterion: every run counts.

## 9. Reporting commitment

The result is reported whatever the outcome, with the verdict first. Every deviation from this document is listed, including:
- reruns;
- interruptions and restarts;
- any change to code after the freeze, recorded with its new hash.

## 10. Runtime estimate

From the smoke and parity timings, sequential: A about 2.3 min per run and B, C, D about 3.6 min each, so about 2.2 h of training for 40 runs. Test evaluation is about 0.3 h. **Total about 2.5 h.**

## 11. Frozen files (sha256)

| File | sha256 |
|---|---|
| `ballcatch360/own/__init__.py` | `51fa2e19f187723e75de01bd861fbc705c1114d04f3c6818da190c43390f6dfd` |
| `ballcatch360/own/actions.py` | `8a4c6ac3e4307dd8d308047f90ffaf454a68ead1f38e79e1c9b05a441ca0c776` |
| `ballcatch360/own/arms.py` | `bafa1206988df70c85b6e44113597663ebc0d85a19aee6088db4d6f5cbc27643` |
| `ballcatch360/own/learner.py` | `1fcd94af5ae5eb962c6476af77ad1fb6a4327fc85a34d2238bd1cef9a3cdfff0` |
| `ballcatch360/own/networks.py` | `6400e20e77ba38b9160013e3be0d25f9cdfc947aaeffd90f91117c1e911dd1e8` |
| `ballcatch360/own/replay.py` | `0dc4071a52c7a749d66166b540692e1ef2244bd50ccadeef1aba4acd2fec32a5` |
| `ballcatch360/own/train.py` | `1a9278b0775656c40650f1475cc52043e1dbc952361123f08f8f9b39abe552dc` |
| `ballcatch360/own/uncertainty.py` | `9f79991e0d049680139029213182d2b5eac4a08f11b62cb4a06383b7154d994a` |
| `tests/own/test_own_impl.py` | `d2d424187be21fb70e7d517af30166b97425f5dbab326925531ad98def4f5795` |
| `tests/own/test_step1_uncertainty.py` | `ddd7d51566d59530b39b5c74408482366266d059e4580064fbf178ae8cc2b621` |
| `experiments/own_replication/run.py` | `e438fe6f31d3ee390e3df850dfc084f898a11871a0a832384de714bc775031bf` |
| `experiments/own_replication/make_testset.py` | `2e7384618492c653de044b76ef5957dd57e03d665d235c01cb5b6af355a60962` |
| `experiments/own_replication/analyze.py` | `fcaf4ea8b01f2da65b1b849ab3e18871ea3c43b5fae05dca42defece65f189e4` |
| `experiments/step3_comparison/analyze.py` | `72af6bbb1cfe21acdb3bcc83870496375b0077660eb33ba0a07b3973dada24ee` |
| `experiments/step2_fixes/common.py` | `78fb77f81761233703d8c63d2e903ffdc68ae0b92988995a692a15d85835b9ec` |
| `experiments/d1_failure_monitoring/bc.py` | `92ddb9675c796aae32efc9dc9aa908c0acaa42eb9bd6ab4f540e9a30efb04704` |
| `ballcatch360/failure_monitor/collect.py` | `fd4e9dbeadab4014621237945aa58bf1d9361e0e806a4a0bfe51bf1cbdd6f298` |
| `ballcatch360/evaluation.py` | `52b77c07717f826e0715aaa02bab1f8a8ae9bd487effd429f756d4a1c6115615` |
| `ballcatch360/scenarios.py` | `992c8edd8b082eb933f9482645d927d72ce8f414bb0c515e7da2bf552867aaaf` |
| `ballcatch360/environment/ball_catching.py` | `1c437030aab620a7f3b6f5fb321ca3808eb38cb198983db561af9fb7fdb5da0d` |
| `ballcatch360/environment/physics_randomization.py` | `905c7a69668858bce84b76ea81a6c1a174f3d4533bde35aca61716724a020ce4` |
| `ballcatch360/environment/arm.xml` | `778c5320a0924d425f30d17e1a101dc7d0225cc347e2fc12903750cc8787e46f` |
| `probly checkout: experiments/ballcatch_movement_timing/timing.py` | `c8937c86e67620148127b7e4625dff59a8ed43d359b848f9d02e5ae8c7ec87ed` |
| `experiments/step2_fixes/20261218-214842/pool/pool_mixed_20261218.npz` | `5377d6673b86fc863427e532f5da778599c16f3438c8076a79dd7f46164d964f` |
| `experiments/own_replication/20261219-113914/prereg/testset.json` | `870f3b80bd766d4d0537d04fd7067db4ca227c7d59fc923ec80ae5481948986c` |
| `uv.lock` | `b75397fda6f9b1898a03853294d394dedb023733588038431fb76d4c9acc824a` |

`dashboard.py` is presentation only and not frozen. The test set's id list sha256 is in `testset_meta.json`.
