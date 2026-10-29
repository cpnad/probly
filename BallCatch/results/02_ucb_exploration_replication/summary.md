1. **Verdict, H2 = C − B (overall test catch):** +3.49 pp [95% CI +2.24, +4.75], SUPPORTED. The Step 3 result replicates; C beat B in 10/10 seeds.
2. **Mean test catch, overall / ID / OOD (%):** A 89.35 / 94.66 / 84.05 · B 91.85 / 94.98 / 88.72 · C 95.34 / 98.31 / 92.38 · D 77.76 / 85.14 / 70.37.
3. **Secondary (overall, pp, 95% CI):**
   - C − A: +5.99 [+2.60, +9.38]
   - C − D: +17.59 [+4.19, +30.99]
   - B − A: +2.50 [−0.06, +5.05]
4. **Crashes:** 0; crash reruns: 0. C 630002 was restarted from scratch after the stop for the runtime switch (item 7).
5. **Flattening** (late slope, pp [95% CI]; all contain 0, so "flattened"): A +0.03 [−2.59, +2.64]; B −1.27 [−2.75, +0.20]; C +0.42 [−1.10, +1.95]; D −8.95 [−21.33, +3.43] (D's mean curve fell 86.5 → 75.1% after 105k).
6. **Total runtime:** 1 h 04 min (11:42:16–12:46:39Z): training 50 min (sequential 11:42–12:01, then 4 workers 12:01–12:32), test 15 min.
7. **Deviations:**
   - Runtime only: switched from sequential to 4 parallel workers at 2026-12-19T12:01:50Z; runs are deterministic, so results are unaffected. A and B 630001 rerun in parallel gave bit-identical weight sha256.
   - C 630002 was stopped at 60k by the switch and restarted from scratch with the same seed (the partial run is kept). The new `parallel.py` calls the frozen `run.one_run` unchanged; 26/26 frozen hashes are unchanged.
   - Test-set generation overlapped the parity runs only in time (concurrent execution, 10:42:24–10:42:53Z), with no shared seeds or RNG state and no data passed between them. The only common input was the training pool file, which both read read-only.
   - Stability (reported, no exclusions): D 630001 (final max Q 206) and D 630006 (max Q 723, test 33.6%, the only run below 50%) are unstable. B 630003 and 630005 exceeded 25 only at 15k.
8. **Test rolled out only after the freeze:** yes.
   - Pre-registration frozen with sha256 `41411a8e…e430`; CONFIRMED at 11:42:16Z.
   - First test rollout at 12:32:06Z; last test started 12:46:16Z.
