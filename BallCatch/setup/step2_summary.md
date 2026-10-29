1. Tests: new 27/28 passed + 1 expected failure (xfail, item 11); existing 33/33 passed (pandas overlay for 2).
2. Fix 1:
   - Measured: exactly 450 updates between syncs (arms A, B). Library defaults? No: `vendor/probly-rl/probly_rl/config.py:59-60` sets `target_update_steps=500`, `train_every=1`. The pilot set 256 and 4 at `ballcatch360/train.py:75-76`.
   - Inheriting branches: none (no team branch sets 256 or 4; deepsea's copy, `deepsea_rl/probly_rl/config.py:59-60`, has 500/1).
3. Fix 2:
   - Ball rests on floor geom `bottom`: yes, 12/12 drops.
   - Ball–wrist contacts: fixed 402 frames, 0 above the floor plane; legacy 847, all above.
   - Wrist mass: 0% change. Inertia Ixx/Iyy −33.6%, Izz −1.7%; centre of mass moves from 32.5 to 22.5 mm.
   - Frozen groups, legacy → fixed: dev-ID 97.60% → 97.64%; dev-OOD 94.64% → 93.96%.
4. Fix 3: 10,000 releases; standard:challenge 5,000:5,000; overlap dev 0, test 0, original pool 0.
5. Fix 4: yes. `ballcatch360/evaluation.py` `catch_summary` reports `catch_rate` and `catch_rate_feasible` per split.
6. Arms B/C:
   - Built via core Probly `ensemble(...)`: yes, `probly.method.ensemble.ensemble(base, num_members=3, reset_params=True)`.
   - Call chain: `make_agent` → `UncertaintyDQN.__init__` (`agent.py:165`) → `EnsembleAdapter.build` (`ensemble.py:228`) → `QEnsemble.__init__` (`ensemble.py:158`).
   - Priors: `WithPrior(net, prior, 3.0)` wraps the base before `ensemble()` (`ensemble.py:152-153`), frozen at `ensemble.py:159-161`.
   - Scale 3.0 is the library default (`config.py:48`). Mask probability 1.0. K = 3.
7. Arm C:
   - σ: population std (ddof 0) over the K members per action, i.e. √epistemic variance from `SecondOrderVarianceDecomposition`.
   - Rule: argmax(mean + β·σ) (`probly_contrib/decider_action/torch.py:46-48`).
   - β = 2.0 (`config.py:35`), constant; no schedule (`beta_now`, `agent.py:339-341`); `ucb_scale="none"`; no ε.
8. Final config: γ 0.985; vanilla DQN target; hard sync; train_every 1; sync every 450 updates; warm-up 600; ε = max(0.06, 0.99987^updates); Adam lr 5e-4; batch 64; replay 100k; no clipping; Huber loss.
9. Smoke runs, 90k transitions, seed 610001, catch on dev-200:

   | Arm | NaN | Max Q | Catch at 15k / 45k / 90k | Wall clock | Result |
   |---|---|---:|---|---:|---|
   | A | no | 12.8 | 0.48 / 0.675 / 0.925 | 87 s | PASS |
   | B | no | 13.8 | 0.475 / 0.635 / 0.78 | 160 s | PASS |
   | C | no | 13.9 | 0.53 / 0.905 / 0.95 | 170 s | PASS |

10. Budget: 150k transitions. Not flattened: A rose 0.815 → 0.925 from 75k to 90k; B is noisy at 0.82 / 0.75 / 0.78 (60k / 75k / 90k); C is near flat at 0.905 / 0.93 / 0.95.
11. Unexpected or deviations:
    - Fixed `fromto .045` leaves the capsule apex flush with the floor, so 402 contact frames remain at the floor plane. The literal no-contact test is marked xfail; `.040` gives 0 contacts. Needs your decision.
    - The library counts syncs in env steps, so the first sync after warm-up comes at 301 updates, then exactly every 450.
    - Replay sampling is with replacement (library) vs without replacement in the original.
    - Arm C as shipped uses no ε at all, only UCB.
    - Fixed geometry: 116 frozen-group outcome flips (50 failure → catch, 66 catch → failure); dev-OOD −0.68 pp.
    - Arm B dev-OOD is non-monotonic: 0.77 / 0.61 / 0.64 at 60k / 75k / 90k.
    - Added an opt-in `cup_geometry` argument to `ball_catching.py` and `physics_randomization.py`; the default is legacy, with unchanged behaviour.
    - `step2_report.md` not written; this summary replaces it.
12. Test scenarios not opened or rolled out: yes. `manifest_test.json` was read only to hash its 9,000 release parameters.
