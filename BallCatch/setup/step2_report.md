# Step 2: agreed fixes applied and stability checked (dev only)

**Scope.** Branch `step2-fixes`, created from `foundation-audit`; nothing is committed. Outputs are in `experiments/step2_fixes/20261218-214842/`.

**What was not touched:**
- No test scenario was opened or rolled out. `manifest_test.json` was read only to hash its release parameters, for the pool disjointness check.
- The vendored `probly_rl` package, existing results, checkpoints, D1 outputs and audit outputs are unchanged.
- The probly checkout is unchanged (126 `git status --short` lines).
- Old geometry, the pilot configuration and the library defaults all stay available. Every new behaviour is opt-in.

**Overall result:**
- All three arms (A, B, C) train stably on the new setup: no NaN, max Q ≤ 13.9, catch rate rising.
- One fix does not fully meet its verification. The specified wrist capsule (`fromto … .045`) still grazes the ball at the floor plane; see section 3.
- Recommended Step 3 budget: **150k transitions**.

## 1. What was changed

| File | Status | Change |
|---|---|---|
| `ballcatch360/environment/ball_catching.py` | modified | Adds `CUP_GEOMETRIES`, `load_model(cup_geometry)` and the argument `BallCatch(cup_geometry="legacy")`. `"fixed"` rewrites the wrist capsule's `fromto` in memory. `arm.xml` is not edited, and the default is byte-for-byte the old model. |
| `ballcatch360/environment/physics_randomization.py` | modified | `RandomizedBallCatch(cup_geometry="legacy")` passes the argument through. The movement-aware `TimingAdjustedBallCatch` inherits it. |
| `ballcatch360/learner.py` | new | Named configs `pilot` (old values, kept) and `ballcatch_original`. `BallCatchDQN`, a subclass of `UncertaintyDQN`, overrides only `epsilon` to give the original per-update schedule. Also defines arms `A`, `B` and `C`, `arm_config` and `make_agent`. |
| `ballcatch360/evaluation.py` | new | `catch_summary(rows)` gives n, catch rate, feasible n and feasible catch rate (margin ≥ 0) per split and overall. |
| `experiments/step2_fixes/common.py` | new | Movement-aware environment with a selectable geometry, `PoolStreamEnv` (training stream from the new pool), a dev-only scenario loader, greedy mean-Q evaluation and Q statistics. |
| `experiments/step2_fixes/make_pool.py` | new | Fix 3: pool generation and the disjointness check. |
| `experiments/step2_fixes/frozen_fixed.py` | new | Frozen D1 groups on all dev scenarios, legacy vs fixed geometry. |
| `experiments/step2_fixes/smoke.py` | new | One-arm smoke training with curves every 15k transitions. |
| `tests/test_step2_fixes.py` | new | 28 tests (27 pass, 1 expected failure, described in section 3). |

**Outputs:**
- `pool/pool_mixed_20261218.npz` and `pool/pool_report.json`;
- `frozen_geometry/frozen_geometry.json` and `rows.json`;
- `smoke/arm_{A,B,C}_seed_610001/{log.json,agent.pt}` and `smoke/arm_*.log`;
- `step2_summary.md`.

**Tests.**
- New: 27 of 28 pass; the 28th is the expected failure.
- Existing BallCatch360 tests: 33 of 33 pass. Two of them need pandas, so I ran them with the pinned overlay `uv run --locked --with pandas==3.1.2 --with pyarrow==26.0.1`.
- `ruff check`: clean.

## 2. Fix 1: target-sync interval, and the library-default finding

**Change.** `ballcatch_original` sets `train_every=1` and `target_update_steps = 450 × train_every` = 450, because `probly_rl` counts the interval in environment steps (`agent.py:500-505`):

```python
            if step >= cfg.learning_starts and step % cfg.train_every == 0 and self.buffer.size >= cfg.batch_size:
                for _ in range(cfg.updates_per_step):
                    self._train_step()
            if step % cfg.target_update_steps == 0:
                self.target.load_from(self.model)
```

**Test.** `test_exactly_450_gradient_updates_between_target_syncs` (arms A and B, 2,437 steps) instruments every target sync and counts the gradient updates between them. Every interval after training starts is **exactly 450 updates**. `test_interval_counts_updates_for_other_train_every` checks that `train_every=2` gives 900 env steps.

**Phase offset.** Training starts at step 600 and syncs fire at env steps 450, 900, 1350, …. So the first sync after training begins comes after 301 updates, and every later one after exactly 450. The original's first sync came at 450 updates. The sync at step 450 copies identical weights, because no update has happened yet.

**Were 256 and `train_every=4` library defaults? No.** The vendored library has:

```python
# vendor/probly-rl/probly_rl/config.py:59-60
    target_update_steps: int = 500
    train_every: int = 1
```

They were set only by the BallCatch pilot:

```python
# ballcatch360/train.py:75-76
        train_every=4,
        target_update_steps=256,
```

**Other team branches** (read-only `git grep` over the 38 remote branches of `origin` and `upstream`):
- No branch sets `target_update_steps=256` or `train_every=4`.
- The DeepSea branch's own copy of the library has the same defaults (`origin/deepsea:deepsea_rl/probly_rl/config.py:59-60`: 500, 1).
- DeepSea's agent dataclass uses `target_update_steps: int = 250` (`deepsea_rl/deepsea_agents.py:49`), its own setting.
- So no branch inherits the pilot values. Nothing was changed anywhere.

## 3. Fix 2: wrist dome (geometry)

**Change.** `cup_geometry="fixed"` replaces `fromto="0 0 0 0 0 .065" size=".02"` with `fromto="0 0 0 0 0 .045" size=".02"`. The capsule's end cap now ends at wrist z = 0.065, which is the top of the cup floor. `"legacy"` remains the default, and `test_legacy_geometry_is_default_and_unchanged` checks it against `arm.xml`.

**Wrist mass and inertia** (`test_fixed_geometry_changes_only_the_wrist_capsule`): the mass is set explicitly in the XML, so it does not change. No other geom or body changes.

| | legacy | fixed | change |
|---|---:|---:|---:|
| Wrist mass | 0.040 kg | 0.040 kg | 0% |
| Inertia Ixx = Iyy | 3.265e-5 kg·m² | 2.169e-5 kg·m² | −33.6% |
| Inertia Izz | 7.535e-6 kg·m² | 7.405e-6 kg·m² | −1.7% |
| Centre of mass above the wrist joint | 32.5 mm | 22.5 mm | −10 mm |
| Total arm mass | 1.669 kg | 1.669 kg | 0% |

**Drop tests.** 12 cases: a static HOME cup, the ball released at rest at offsets 0 / 5 / 20 / 40 mm from the cup centre, restitution 0.1 / 0.4 / 0.6. Results are frame counts with any ball–wrist contact.

| | legacy | fixed |
|---|---:|---:|
| Ball at rest touching only `bottom` | 12 / 12 | 12 / 12 |
| Ball centre at rest | 18 mm above the floor | 18 mm above the floor |
| Ball–wrist contact frames | 847 | 402 |
| …of which above the floor plane (> 0.1 mm) | 847 (dome, contact up to ~20 mm high) | **0** |
| Resting ball gets caught (`test_catch_triggers_for_resting_ball`) | yes | yes |

**The verification is only partly met.**
- The dome is gone: no contact anywhere above the floor plane, and the ball comes to rest on `bottom`.
- But "no ball–wrist contact inside the cup" is **not** met. The capsule's apex now sits flush with the floor surface. Impacts within about 1 cm of the centre sink into the soft contact (up to 3.7 mm) and touch the apex; the contact points are at or just below the floor plane (highest −0.01 mm).
- The literal test `test_fixed_geometry_no_wrist_contact_at_all_centre_drop` is marked `xfail(strict=True)` with this reason, so it will flag the change if the behaviour changes.
- Measured alternatives, not applied: `fromto … .044` gives 61 contact frames; `.040` gives **0**.
- **Decision for you:** keep `.045` as agreed, or end the capsule below the floor top, e.g. `.040`, which is still hidden inside the 14 mm floor box. All smoke runs below use `.045`.

**Frozen original groups on all dev scenarios.** Information only. These are the 3 D1 groups × 834 scenarios per split, greedy on mean Q, using the movement-aware environment and the same code for both geometries. The legacy column exactly reproduces the D1 Phase 1 logs.

| | legacy | fixed |
|---|---:|---:|
| dev-ID catch rate (n = 2,502) | 97.60% | 97.64% |
| dev-ID, feasible throws (n = 2,454) | 98.86% | 98.90% |
| dev-OOD catch rate (n = 2,502) | 94.64% | 93.96% |
| dev-OOD, feasible throws (n = 2,484) | 95.05% | 94.36% |

- Outcome flips from legacy to fixed: 50 failures become catches and 66 catches become failures.
- Per group, ID / OOD, legacy → fixed:
  - 350001: 97.24 / 93.88 → 97.12 / 93.53
  - 350011: 97.24 / 94.72 → 97.24 / 94.00
  - 350021: 98.32 / 95.32 → 98.56 / 94.36
- These policies were trained with the dome, so this does not measure the effect on retrained policies.

## 4. Fix 3: new training pool

`make_pool.py` generates `pool/pool_mixed_20261218.npz` (sha256 `5377d667…964f`):
- Seed `20261218_20`.
- 10,000 releases from `sample_trajectory`, alternating standard and challenge, so exactly **5,000 : 5,000**.
- Releases are stored in original coordinates, as in the D1 manifests. The training environment applies the movement-aware timing at reset.
- Physics is drawn per training episode from `sample_physics` (the familiar range) by `PoolStreamEnv`, using `default_rng([20261218_21, seed, episode])`.

Hash check, using `bc.release_hash` (release rounded to 1e-12):

| Compared with | Releases | Overlap |
|---|---:|---:|
| Itself (unique) | 10,000 | 10,000 unique |
| All dev manifests (`dev_existing`, `dev_pilot`, `dev_extension`) | 1,668 | **0** |
| Fresh test manifest (release fields hashed only) | 9,000 | **0** |
| Original 10,000-release pool | 10,000 | **0** |

- All releases pass `adjusted_release`.
- 25 of them (0.25%) have their release height clamped to 0.75 by the movement-aware timing; this is the existing behaviour.
- The original pool's geometric rejection filter would reject 0 of them. I did not apply it, so the pool matches how the dev scenarios were generated.

## 5. Fix 4: reporting

`ballcatch360.evaluation.catch_summary` returns, for each split (ID, OOD) and for all scenarios together:
- `n` and `catch_rate`;
- `n_feasible` and `catch_rate_feasible`, where feasible means privileged margin ≥ 0. The margin is taken from the dev manifest (`privileged_margin_s`).

Infeasible throws stay in the overall rate. The smoke evaluation and `frozen_fixed.py` use this function. Test: `test_catch_summary_reports_feasible_rate_per_split`.

## 6. Final configuration of the three arms

All arms use `ballcatch360.learner.ballcatch_original` through `make_agent(arm, …)`:

| Setting | Value (all arms) |
|---|---|
| Discount γ | 0.985 |
| Target value | vanilla DQN, max over the target network (`double_dqn=False`) |
| Target network | hard copy every 450 gradient updates (`target_update_steps=450`, `train_every=1`) |
| Updates | 1 per transition (`updates_per_step=1`) |
| Warm-up | 600 transitions (`learning_starts=600`) |
| ε (arms A and B) | max(0.06, 0.99987^updates), counted in gradient updates made before the action (`BallCatchDQN.epsilon`). Reaches 0.06 after about 21.6k updates. |
| Optimizer | Adam, lr 5e-4, one optimizer over all trainable member parameters |
| Loss | Huber (SmoothL1, β = 1); for K > 1, the mask-weighted mean over members and batch |
| Batch / replay | 64 / 100k transitions, uniform sampling with replacement (library) |
| Gradient clipping | none (`grad_clip=inf`) |
| Network | 30-64-64-7 ReLU per member (`hidden=64`, `layers=2`) |
| Returns | one-step (`n_step=1`); time-limit truncation bootstraps, `done` = terminated only |
| Bootstrap mask | `mask_prob=1.0`: every member trains on every sample |
| Evaluation | greedy on mean Q over members, 200 dev scenarios, the same scenario seeds for every arm |
| Training data | movement-aware environment, `cup_geometry="fixed"`, new mixed pool, `sample_physics`. The stream key is the seed, so arms with the same seed see the same episodes. |

| Arm | Members K | Prior | Action rule during training |
|---|---:|---|---|
| A | 1 | none (`prior_scale=0`); a plain network, no probly ensemble | ε-greedy |
| B | 3 | randomized prior, scale 3.0 | ε-greedy on the mean Q |
| C | 3 | randomized prior, scale 3.0 | UCB as shipped; no ε |

**How arms B and C are built:**
- **Call chain:** `make_agent` → `UncertaintyDQN.__init__` (`agent.py:165`, `ADAPTERS["ensemble"]`) → `EnsembleAdapter.build` (`ensemble.py:228`) → `QEnsemble.__init__`. That last call uses core Probly: `probly.method.ensemble.ensemble(base, num_members=3, reset_params=True)` (`ensemble.py:158`).
- **Priors:** they are added in `QEnsemble.__init__` before `ensemble(...)` is called, so each member gets its own trainable network and its own frozen prior (`ensemble.py:152-161`):

  ```python
          if prior_scale > 0:
              base = WithPrior(base, make(), prior_scale)
          ...
              self.members = ensemble(base, num_members=num_members, reset_params=True)
          for name, p in self.members.named_parameters():
              if ".prior." in f".{name}":
                  p.requires_grad_(False)
  ```

- **Prior scale:** the team default from the shared library, `config.py:48`: `prior_scale: float = 3.0  # ensemble: weight of the fixed random prior network, 0 = off`.
- **Target networks:** each member has its own target network (`agent.target = model.copy()`, a deep copy of all members). The test checks that no parameter is shared and that the priors differ between members.

**Arm C's UCB, as shipped:**
- **Rule:** `action_from_ucb(sample, beta)` = argmax over actions of (mean + β·σ) (`probly_contrib/decider_action/torch.py:46-48`).
- **σ:** the square root of the epistemic variance from probly's `SecondOrderVarianceDecomposition`. For point-valued members this is the population standard deviation (ddof 0) of the K Q-values per action.
- **β:** 2.0, from `config.py:35`: `beta: float = 2.0  # UCB weight of sigma`.
- **No schedule:** `beta_now()` returns `cfg.beta` when there is no bandit (`agent.py:339-341`; `beta_arms=""`), and `ucb_scale="none"`.
- **No ε:** in `explore="ucb"` the library returns the UCB action before the ε step (`agent.py:294-295`), so arm C has no ε-greedy component.

## 7. Smoke training (fixed geometry, new pool, 1 seed, 90k transitions)

**Setup.**
- Seed 610001 for every arm.
- Evaluation every 15k transitions on 200 dev scenarios (`dev_existing` + `dev_pilot`: 100 ID + 100 OOD; 195 feasible).
- Each arm gets the same scenario seeds (common random numbers).
- Max Q is taken over the visited evaluation states and up to 5,000 replay states.

**Runtime estimate made first:** 3k-transition pilots projected about 70 s / 140 s / 160 s of training per 90k for A / B / C, under 10 minutes in total.

**Actual wall clock** (run in parallel):

| Arm | Training | Evaluation | Total |
|---|---:|---:|---:|
| A | 73 s | 14 s | 87 s |
| B | 144 s | 16 s | 160 s |
| C | 155 s | 16 s | 170 s |

**Learning curves.** Each cell is catch rate ID / OOD, followed by the max Q over all members and states.

| Transitions | A | B | C |
|---:|---|---|---|
| 15k | 0.53 / 0.43 · 10.0 | 0.57 / 0.38 · 13.1 | 0.71 / 0.35 · 10.0 |
| 30k | 0.76 / 0.58 · 8.8 | 0.65 / 0.49 · 9.7 | 0.83 / 0.76 · 10.6 |
| 45k | 0.69 / 0.66 · 8.8 | 0.72 / 0.55 · 11.3 | 0.93 / 0.88 · 12.4 |
| 60k | 0.87 / 0.81 · 10.4 | 0.87 / 0.77 · 13.6 | 0.96 / 0.85 · 13.9 |
| 75k | 0.88 / 0.75 · 12.8 | 0.89 / 0.61 · 13.8 | 0.98 / 0.88 · 13.1 |
| 90k | 0.95 / 0.90 · 12.8 | 0.92 / 0.64 · 13.7 | 0.98 / 0.92 · 12.7 |

**Q-values per member at 90k** (replay states):
- Max Q: A 12.8; B 13.2 / 13.3 / 13.1; C 12.3 / 12.2 / 12.0.
- Mean Q on evaluation states: A 6.1; B 5.9 / 5.8 / 6.3; C 6.8 / 6.9 / 6.7.
- The members track each other closely, with none drifting away, unlike the pilot.

**Feasible-throw catch rate, ID, at 90k:** A 0.969, B 0.938, C 1.000.

**Stability verdict:**

| Criterion | A | B | C |
|---|---|---|---|
| No NaN (parameters, evaluation Q and replay Q at every checkpoint) | ✓ | ✓ | ✓ |
| Max Q over visited states ≤ 25 (return bound ≈ 17) | ✓ 12.8 | ✓ 13.8 | ✓ 13.9 |
| Catch rate rising over training (all scenarios, 15k → 90k) | ✓ 0.48 → 0.925 | ✓ 0.475 → 0.78 (non-monotonic after 60k) | ✓ 0.53 → 0.95 |
| **Result** | **PASS** | **PASS** | **PASS** |

**Caveats.**
- These are stability numbers only, from one seed per arm on 200 scenarios, where one scenario is 0.5 pp and the standard error is about ±3 pp. They are not a comparison of A, B and C, and nothing was changed because of them.
- No setting was changed at any point because of these results.

## 8. Training budget for Step 3

**Recommendation: 150k transitions per run, with the 15k-step evaluation curves kept.** At 90k the curves have not clearly flattened on the mixed throws:
- **A** is still rising: 0.84 → 0.815 → 0.925 (all scenarios, 60k / 75k / 90k).
- **B** is noisy and below its ID level on OOD: 0.82 → 0.75 → 0.78.
- **C** is close to flat: 0.905 → 0.93 → 0.95.

A run budget below the point where any arm has flattened would mix learning speed into the comparison. 150k adds about 67% compute, roughly 2.5 / 4.5 / 5 minutes per run for A / B / C on this machine. If the 120k–150k points of the curves are still rising in Step 3, that should be reported rather than the budget being extended afterwards.

## 9. Deviations and unexpected findings

1. **Capsule apex flush with the floor.** With the specified `.045`, 402 contact frames remain at the floor plane in 12 drops (none above it). `.040` gives 0. Not applied; needs your decision (section 3).
2. **Sync phase offset.** The first target sync after warm-up comes at 301 updates; every later one is exactly 450 apart (section 2).
3. **Replay sampling.** The library samples with replacement; the original DQN sampled without replacement. This was kept as shipped, since you did not ask for a change.
4. **No ε in arm C.** As shipped, UCB mode has no ε-greedy component.
5. **Frozen groups under the fixed geometry.** dev-OOD drops by 0.68 pp, with 116 outcome flips in both directions.
6. **Arm B's dev-OOD curve is non-monotonic after 60k** (0.77 / 0.61 / 0.64), with one seed.
7. **Environment files edited.** I edited two existing files to add the opt-in `cup_geometry` argument. The default stays legacy, and a test checks that the legacy model is unchanged.
8. **Library's built-in evaluation.** It runs once at the end (`eval_points=1`, `eval_episodes=1`) on a separate training-distribution stream. It is negligible and not used for any reported number.
