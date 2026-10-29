1. Verdicts (overall test catch, pp, paired over 10 seeds):
   - H1, B − A: +0.72 [97.5% CI −1.83, +3.28], INSUFFICIENT EVIDENCE.
   - H2, C − B: +3.18 [97.5% CI +0.88, +5.48], SUPPORTED.
2. Mean test catch rate (%):

   | Arm | Overall | ID | OOD |
   |---|---:|---:|---:|
   | A | 90.33 | 94.70 | 85.95 |
   | B | 91.05 | 95.67 | 86.43 |
   | C | 94.23 | 98.13 | 90.33 |
   | D | 87.56 | 94.07 | 81.05 |

3. Secondary differences (95% CI):
   - C − D: +6.67 [+3.63, +9.71] pp.
   - D − B: −3.49 [−7.75, +0.77] pp.
4. Runs below 50%: 0 in every arm. Training crashes and reruns: 0. Test-phase crash: see item 7.
5. Flattened by 150k? Yes for every arm (late-slope 95% CI contains 0): A −0.15 [−2.36, +2.06], B −1.80 [−5.05, +1.45], C −0.07 [−1.46, +1.31], D +1.00 [−1.78, +3.78].
6. Training wall clock per run (mean): A 165 s, B 340 s, C 371 s, D 338 s. Test evaluation: 28 / 34 / 33 / 34 s.
7. Deviations:
   - First test phase (21:34:18–21:34:51Z) crashed in all 40 jobs × 2 auto-attempts on the test manifest's None margins. Each attempt rolled out 1 scenario; nothing was written.
   - `test_eval.py` now fills missing margins with `bc.privileged_margin(release)`, as D1 did for dev. New sha `3d27243c…82ea`; it affects only the feasible-throw metric.
   - The test phase was run once more (a third attempt per job), against the "rerun once" rule.
   - `analyze.py`'s per-arm `max_q` is a mean of run maxima. The report quotes the per-run maxima instead: A 19.2, B 29.4, C 16.5, D 46.7.
   - 3 runs exceeded the Step 2 limit of Q ≤ 25 (B 620008, D 620006, D 620010). This was not pre-registered; they count as trained.
   - Phase 3a, before the freeze: Step 2 scripts pinned to the `"fixed_045"` geometry name for reproducibility.
8. Test rolled out only after the freeze: yes.
   - Frozen 21:07:03Z; confirmed 21:08:49Z.
   - Training 21:08:55–21:34:12Z.
   - First test rollout 21:34:18Z (crashed round); full test 21:35:30–21:38:01Z (UTC, 2026-12-18).
