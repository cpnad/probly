# Own implementation on core Probly: replication of Step 3

**Verdict: H2 replicates.** UCB with Probly σ beats ε-greedy on the same ensemble with independent code, on fresh test throws.

**C − B = +3.49 pp [95% CI +2.24, +4.75], SUPPORTED.** C beat B in all 10 seeds. Step 3, with the shared learner on a different test set, found +3.18 pp [97.5% CI +0.88, +5.48].

The pre-registration is `prereg/preregistration.md`, sha256 `41411a8e…e430`. It was frozen before any main run and confirmed by the user at 11:42:16Z. All times are UTC on 2026-12-19.

## Question and design

**Question:** does the Step 3 result replicate with an independent implementation on fresh test throws?

**Implementation:**
- `ballcatch360/own/` (8 files, 488 lines) is written from scratch.
- It uses core Probly only: `ensemble(..., reset_params=True)` at `uncertainty.py:39`, and `TorchSample` + `SecondOrderVarianceDecomposition` for σ at `uncertainty.py:72-74`.
- It imports nothing from `probly_rl`, `probly_contrib` or `vendor/`. Two import-guard tests enforce this, and the full suite passes 34/34.
- The rest of the setup is unchanged from Step 3:
  - per-member Huber TD loss against each member's own target; γ 0.985; Adam 5e-4; batch 64; replay 100k;
  - 1 update per transition after a 600-transition warm-up; target sync every 450 updates;
  - cup geometry `.040`, the mixed pool and movement-aware timing.

**Arms:**
- A: one DQN with ε-greedy.
- B: K = 3 with frozen priors (scale 3), ε-greedy on μ.
- C: as B, but UCB on μ + 2σ, with no ε.
- D: as B, but greedy on μ, with no ε.

**Runs:** seeds 630001–630010, paired. 150k transitions, final model only.

**Test:** a new set of 2,000 throws (seed 2026121901; 1,000 ID + 1,000 OOD; 50:50 standard:challenge). By hash it is disjoint from both training pools, all dev manifests, the D1 test sets and the Step 3 subset. Each final model was evaluated greedily on μ.

**Primary analysis:** the paired 95% t interval (df 9) against a 2.0 pp bar. The verdict rules are imported unchanged from Step 3.

**Checks before the freeze:**
- Smoke run: all 4 arms passed.
- Parity with Step 3's dev-200 finals:

  | Arm | Own | Step 3 |
  |---|---:|---:|
  | A | 90.50 | 90.25 |
  | B | 87.67 | 91.40 |
  | C | 90.67 | 93.05 |

  All three are within ±5 pp, under the stability reading the user accepted (§8 of the pre-registration).

## Primary result

| | Overall | ID | OOD | Feasible throws only |
|---|---|---|---|---|
| **H2: C − B** | **+3.49 [+2.24, +4.75]** | +3.33 [+2.53, +4.13] | +3.66 [+1.71, +5.61] | +3.30 [+2.04, +4.55] |

Per seed (pp): 5.30, 1.85, 2.25, 1.00, 6.20, 2.40, 2.50, 5.50, 3.90, 4.05.

## Secondary results (descriptive; 95% paired t)

**Mean test catch rate** (%):

| Arm | Overall | ID | OOD | Step 3 overall |
|---|---:|---:|---:|---:|
| A · DQN | 89.35 | 94.66 | 84.05 | 90.33 |
| B · ensemble ε-greedy | 91.85 | 94.98 | 88.72 | 91.05 |
| C · ensemble UCB | **95.34** | **98.31** | **92.38** | 94.23 |
| D · ensemble greedy | 77.76 | 85.14 | 70.37 | 87.56 |

**Paired differences** (pp):

| Comparison | Overall | ID | OOD |
|---|---|---|---|
| C − A | +5.99 [+2.60, +9.38] | +3.65 [+1.28, +6.02] | +8.33 [+3.62, +13.04] |
| C − D | +17.59 [+4.19, +30.99] | +13.17 [−0.12, +26.46] | +22.01 [+8.26, +35.76] |
| B − A | +2.50 [−0.06, +5.05] | +0.32 [−1.54, +2.18] | +4.67 [+0.82, +8.52] |

- **C − D:** inflated by two collapsed D runs (see Stability). Its direction matches Step 3 (+6.67).
- **B − A:** the interval just includes 0; the gain is on OOD throws.

**Learning-curve area** (mean dev-200, %): A 78.75, B 80.59, C 83.33, D 75.33.
- C − B +2.74 [−0.66, +6.15]; C − A +4.57 [+2.88, +6.27].

**Flattening** (the 135k/150k checkpoints minus 105k/120k, in pp; all four intervals contain 0, so all read as "flattened" under the pre-registered rule):
- A +0.03 [−2.59, +2.64]
- B −1.27 [−2.75, +0.20]
- C +0.42 [−1.10, +1.95]
- D −8.95 [−21.33, +3.43]

D's interval is wide and its mean curve falls from 86.5% at 105k to 75.1% at 150k, so "flattened" is a weak description for D.

**Stability** (no NaN in any run; stability is reported but excludes no run):
- **D, 2 runs unstable:**
  - 630001: max Q 206 at the final checkpoint;
  - 630006: max Q 723, dev-200 falling 86 → 24%, test 33.6%. This is the only run below 50%.
  - D 630009 is stable but weak, at 52.6%.
- **B:** 2 runs exceeded 25 only at 15k (630003: 27.1; 630005: 29.4) and recovered.
- **A and C:** max Q ≤ 18.2 throughout. Every C run stayed at ≤ 13.8.

**Compute** (mean per run; CPU time within 1% of wall clock):

| Arm | Training | Test evaluation |
|---|---:|---:|
| A | 144 s | 19 s |
| B | 222 s | 22 s |
| C | 224 s | 22 s |
| D | 223 s | 24 s |

Total from confirmation to the last test result: 1 h 04 min.

## Limitations

- **One environment and one setting:** one learner setting, prior scale 3 and β = 2, none of them tuned.
- **Not fully independent:** the environment, pool stream and greedy evaluation rollout are shared with Step 3. Only the agent was rewritten.
- **What the intervals cover:** variation across seeds, with the 2,000 test throws held fixed.
- **Comparing with Step 3 is approximate:** the test sets and the primary interval levels differ (95% here, 97.5% in Step 3).
- **D is unstable without exploration:** the large C − D gap is partly a statement about that, not only about σ.

## Deviations from the pre-registration

1. Runtime only: switched from sequential to 4 parallel workers at 2026-12-19T12:01:50Z; runs are deterministic, so results are unaffected.
   - Checked before switching: A and B 630001, rerun through the parallel launcher, gave bit-identical final weights (sha256), curves, Q statistics and action logs.
   - The new launcher, `parallel.py`, calls the frozen `run.one_run` unchanged. All 26 frozen files still matched after the runs.
2. C 630002 was stopped at 60k by the switch (12:01:45Z) and restarted from scratch with the same seed. The partial run is kept as `main/arm_C_seed_630002_interrupted_*`. There were no crashes and no crash reruns.
3. The test evaluation ran sequentially (12:32:06–12:46:39Z), after all training had finished.

**Files:**
- **Pre-registration:** `prereg/` (pre-registration, hash, CONFIRMED marker, test set and metadata).
- **Main runs:** `main/arm_*_seed_*/` (`log.json`, `final_members.pt`).
- **Test results:** `test/*.json` and `test_rows.parquet`.
- **Analysis:** `results.json`, `dashboard.html` and `progress.log`.
- **Checks:** `smoke/`, `parity/` and `part5_check.md`.
