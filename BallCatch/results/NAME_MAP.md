# Name map

Every file in `BallCatch/` and where it came from. The originals stay frozen and unchanged in their projects.
"Frozen sha256" is the hash of the original file; for code it matches the frozen-file table in
`results/02_ucb_exploration_replication/prereg/preregistration.md` (section 11) where the file is listed there.
"Identical" means the copy is byte-for-byte the original (same sha256).

Sources: **BallCatch360-Probly-RL** is the standalone project (only commit: 8b4c673; the replication code was never committed there).
**probly checkout** is the team fork on branch `robotic-arm-ball-catching` (now archived as `RobotArm_BallCatch_Archive`, commit 6f7e596).


## ucb_ensemble_agent/

- `ucb_ensemble_agent/__init__.py`
  - from `ballcatch360/own/__init__.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `51fa2e19f187723e75de01bd861fbc705c1114d04f3c6818da190c43390f6dfd`
  - copy: identical
- `ucb_ensemble_agent/probly_uncertainty.py`
  - from `ballcatch360/own/uncertainty.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `9f79991e0d049680139029213182d2b5eac4a08f11b62cb4a06383b7154d994a`
  - change: imports renamed
- `ucb_ensemble_agent/q_networks.py`
  - from `ballcatch360/own/networks.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `6400e20e77ba38b9160013e3be0d25f9cdfc947aaeffd90f91117c1e911dd1e8`
  - copy: identical
- `ucb_ensemble_agent/agent_variants.py`
  - from `ballcatch360/own/arms.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `bafa1206988df70c85b6e44113597663ebc0d85a19aee6088db4d6f5cbc27643`
  - change: imports renamed
- `ucb_ensemble_agent/ensemble_learner.py`
  - from `ballcatch360/own/learner.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `1fcd94af5ae5eb962c6476af77ad1fb6a4327fc85a34d2238bd1cef9a3cdfff0`
  - change: imports renamed
- `ucb_ensemble_agent/replay_buffer.py`
  - from `ballcatch360/own/replay.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `0dc4071a52c7a749d66166b540692e1ef2244bd50ccadeef1aba4acd2fec32a5`
  - copy: identical
- `ucb_ensemble_agent/action_choice.py`
  - from `ballcatch360/own/actions.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `8a4c6ac3e4307dd8d308047f90ffaf454a68ead1f38e79e1c9b05a441ca0c776`
  - copy: identical
- `ucb_ensemble_agent/training_loop.py`
  - from `ballcatch360/own/train.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `1a9278b0775656c40650f1475cc52043e1dbc952361123f08f8f9b39abe552dc`
  - change: imports renamed, docstring paths

## environment/

- `environment/__init__.py`
  - from `ballcatch360/environment/__init__.py` (BallCatch360-Probly-RL, commit 8b4c673)
  - frozen sha256 `3d55253bd69ea90e82960f67008bc36d9861276a154d378c8004ff102b90b5e8`
  - copy: identical
- `environment/ball_catching.py`
  - from `ballcatch360/environment/ball_catching.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `1c437030aab620a7f3b6f5fb321ca3808eb38cb198983db561af9fb7fdb5da0d`
  - copy: identical
- `environment/physics_randomization.py`
  - from `ballcatch360/environment/physics_randomization.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `905c7a69668858bce84b76ea81a6c1a174f3d4533bde35aca61716724a020ce4`
  - copy: identical
- `environment/arm.xml`
  - from `ballcatch360/environment/arm.xml` (BallCatch360-Probly-RL, commit 8b4c673)
  - frozen sha256 `778c5320a0924d425f30d17e1a101dc7d0225cc347e2fc12903750cc8787e46f`
  - copy: identical
- `environment/movement_timing.py`
  - from `experiments/ballcatch_movement_timing/timing.py` (probly checkout, branch robotic-arm-ball-catching, staged, never committed (index on 6f7e596))
  - frozen sha256 `c8937c86e67620148127b7e4625dff59a8ed43d359b848f9d02e5ae8c7ec87ed`
  - copy: identical
- `environment/throw_scenarios.py`
  - from `ballcatch360/scenarios.py` (BallCatch360-Probly-RL, commit 8b4c673)
  - frozen sha256 `992c8edd8b082eb933f9482645d927d72ce8f414bb0c515e7da2bf552867aaaf`
  - change: relative imports

## evaluation/

- `evaluation/catch_summary.py`
  - from `ballcatch360/evaluation.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `52b77c07717f826e0715aaa02bab1f8a8ae9bd487effd429f756d4a1c6115615`
  - copy: identical
- `evaluation/episode_rollout.py`
  - from `ballcatch360/failure_monitor/collect.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `fd4e9dbeadab4014621237945aa58bf1d9361e0e806a4a0bfe51bf1cbdd6f298`
  - copy: identical
- `evaluation/analyze_replication.py`
  - from `experiments/own_replication/analyze.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `fcaf4ea8b01f2da65b1b849ab3e18871ea3c43b5fae05dca42defece65f189e4`
  - change: imports verdict_rules directly, docstring
- `evaluation/verdict_rules.py`
  - from `experiments/step3_comparison/analyze.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `72af6bbb1cfe21acdb3bcc83870496375b0077660eb33ba0a07b3973dada24ee`
  - change: docstring only
- `evaluation/make_dashboard.py`
  - from `experiments/own_replication/dashboard.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `e52b01ea12607b83ee9fc0ee48c7302d3ae3f745ddd5dea916781f28fee40af1`
  - change: imports dashboard_layout directly, paths
- `evaluation/dashboard_layout.py`
  - from `experiments/step3_comparison/dashboard.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `7add21103bd72ce53c54b1b9ba7473868102e79823edd6a93f275a66fa56c526`
  - change: docstring only
- `evaluation/check_test_throws.py`
  - from `experiments/own_replication/make_testset.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `2e7384618492c653de044b76ef5957dd57e03d665d235c01cb5b6af355a60962`
  - change: new: re-draws the test throws and checks them against the frozen file (replaces make_testset.py)

## training/

- `training/run_replication.py`
  - from `experiments/own_replication/run.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `e438fe6f31d3ee390e3df850dfc084f898a11871a0a832384de714bc775031bf`
  - change: imports, paths, test-throw file names, docstring
- `training/run_parallel.py`
  - from `experiments/own_replication/parallel.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `d9ba1fe0b49e0be687d2cdcde07778aecbfafa0ff910e7dd9893a69f8ec5839c`
  - change: import name, docstring; stray characters `clau` after `set_num_threads(1)` (added to the original on 2026-12-20, after the runs) removed
- `training/reproduce_one_run.py`
  - new
- `training/mixed_training_pool.npz`
  - from `experiments/step2_fixes/20261218-214842/pool/pool_mixed_20261218.npz` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `5377d6673b86fc863427e532f5da778599c16f3438c8076a79dd7f46164d964f`
  - copy: identical
- `training/mixed_training_pool.json`
  - from `experiments/step2_fixes/20261218-214842/pool/pool_report.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `67ce5437ee9db864df47f7b57449d7f6d13f28ad0771dbd15f25f62538c3b4a8`
  - copy: identical
- `training/dev_throws_existing.json`
  - from `experiments/d1_failure_monitoring/20261218-143630/phase1/manifest_dev_existing.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `948420b2c2fcd5216adcb2592e4e0a51f015be2bf466ffd3db77f45198ebd21a`
  - copy: identical
- `training/dev_throws_pilot.json`
  - from `experiments/d1_failure_monitoring/20261218-143630/phase1/manifest_dev_pilot.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `583b17add89499145f19717d3eb30aafa4960b740b004fb6f1bf6338cc0daf74`
  - copy: identical

## setup/

- `setup/training_environment.py`
  - from `experiments/step2_fixes/common.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `78fb77f81761233703d8c63d2e903ffdc68ae0b92988995a692a15d85835b9ec`
  - from `experiments/d1_failure_monitoring/bc.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `92ddb9675c796aae32efc9dc9aa908c0acaa42eb9bd6ab4f540e9a30efb04704`
  - change: merged and trimmed: margin code, old-pool hash check and the shared-learner network loader removed; dev throws read from training/
- `setup/step2_report.md`
  - from `experiments/step2_fixes/20261218-214842/step2_report.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `e691f975610be2ff4799c62bb8efdc4b7b34c2d56da5ee76b77a979d2af5f887`
  - copy: identical
- `setup/step2_summary.md`
  - from `experiments/step2_fixes/20261218-214842/step2_summary.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `a0f9df24d4aed20f7001d4290412a5ac65f3f71dd52e840c5a4abff5e82ed292`
  - copy: identical
- `setup/frozen_geometry/frozen_geometry.json`
  - from `experiments/step2_fixes/20261218-214842/frozen_geometry/frozen_geometry.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `1f695e0c40e7fea02af53d45260e10d6a455e0e134760b8ba769df9a50fdeb6b`
  - copy: identical
- `setup/frozen_geometry/rows.json`
  - from `experiments/step2_fixes/20261218-214842/frozen_geometry/rows.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `c3de1e1728eacf208bbb3744315b1810203d5bfab5dc8b50cb49c1d554d2d371`
  - copy: identical

## tests/

- `tests/test_ucb_ensemble_agent.py`
  - from `tests/own/test_own_impl.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `d2d424187be21fb70e7d517af30166b97425f5dbab326925531ad98def4f5795`
  - change: imports and paths renamed
- `tests/test_probly_uncertainty.py`
  - from `tests/own/test_step1_uncertainty.py` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `ddd7d51566d59530b39b5c74408482366266d059e4580064fbf178ae8cc2b621`
  - change: imports and paths renamed

## results/01_ucb_exploration_first_result/

- `results/01_ucb_exploration_first_result/summary.md`
  - from `experiments/step3_comparison/20261218-220236/step3_summary.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `ea7e943f3ebfb96bb4a5674ad7dcfbf9d3106536cd54af8364c51917947b63d2`
  - copy: identical
- `results/01_ucb_exploration_first_result/report.md`
  - from `experiments/step3_comparison/20261218-220236/report.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `3ab157ac600662d9bd86d95fb0f8ba5a698559b9455fa456a6759e9aac16ddb1`
  - copy: identical
- `results/01_ucb_exploration_first_result/dashboard.html`
  - from `experiments/step3_comparison/20261218-220236/dashboard.html` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `575fa55d195206c4fdc267356e255fb48a6fecff12587745bedd3648962120e0`
  - copy: identical
- `results/01_ucb_exploration_first_result/results.json`
  - from `experiments/step3_comparison/20261218-220236/results.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `2caf7ee31ca818c8efac2a5bac23e7e203966082b6d85089562707423d23a986`
  - copy: identical
- `results/01_ucb_exploration_first_result/prereg/preregistration.md`
  - from `experiments/step3_comparison/20261218-220236/prereg/preregistration.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `dbeeb11176942e66fa816173b3873e0a2650bc3ba4adb6f3a192065852281762`
  - copy: identical
- `results/01_ucb_exploration_first_result/prereg/preregistration.sha256`
  - from `experiments/step3_comparison/20261218-220236/prereg/preregistration.sha256` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `55ac4e1e96e8905ddaa6bb0d70209e3e7aa1f57ac5698049afa05d7133d29a90`
  - copy: identical

## results/02_ucb_exploration_replication/

- `results/02_ucb_exploration_replication/summary.md`
  - from `experiments/own_replication/20261219-113914/own_summary.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `9df7fbdef7bdcec50ba47d7471fc136db239a890fa6ad5c73aaabe939660ec16`
  - copy: identical
- `results/02_ucb_exploration_replication/report.md`
  - from `experiments/own_replication/20261219-113914/report.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `32f048ec04cdfb51de8c008c9c6672559cd1deb1ff4601698aa6dec80fc95153`
  - copy: identical
- `results/02_ucb_exploration_replication/dashboard.html`
  - from `experiments/own_replication/20261219-113914/dashboard.html` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `27b2c652cb8f8eaa77022c163fc2e62b99e87a6951ad9efdf616cabe7e9d93e8`
  - copy: identical
- `results/02_ucb_exploration_replication/results.json`
  - from `experiments/own_replication/20261219-113914/results.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `fe88dfb7fa46133dc7097d2dae78d677a975cad7e1e517946122675be6acb0a9`
  - copy: identical
- `results/02_ucb_exploration_replication/final_weights_sha256.json`
  - new: the final_members_sha256 field of each main run's log.json
- `results/02_ucb_exploration_replication/prereg/preregistration.md`
  - from `experiments/own_replication/20261219-113914/prereg/preregistration.md` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `41411a8ecfd6725da1c78f45d321e77b21e7efc9aa21e6b12dd93ba6ae52e430`
  - copy: identical
- `results/02_ucb_exploration_replication/prereg/preregistration.sha256`
  - from `experiments/own_replication/20261219-113914/prereg/preregistration.sha256` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `0b5caa524fa07fde9f0bbc4e9978e31f521fe5a00d9c61c3b4fd0d4091b6a660`
  - copy: identical
- `results/02_ucb_exploration_replication/prereg/CONFIRMED`
  - from `experiments/own_replication/20261219-113914/prereg/CONFIRMED` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `ef3449b08b345539e0f27cb060f02f3f10510acab2217cd8f575ab9d50b47e3d`
  - copy: identical
- `results/02_ucb_exploration_replication/prereg/test_throws.json`
  - from `experiments/own_replication/20261219-113914/prereg/testset.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `870f3b80bd766d4d0537d04fd7067db4ca227c7d59fc923ec80ae5481948986c`
  - copy: identical
- `results/02_ucb_exploration_replication/prereg/test_throws_meta.json`
  - from `experiments/own_replication/20261219-113914/prereg/testset_meta.json` (BallCatch360-Probly-RL, uncommitted (working tree on 8b4c673))
  - frozen sha256 `56537aed735bae83f5240a8ec59be0af0a85d8e77c705c64f5b9a67b57730e2f`
  - copy: identical

## Not copied

- Model weights (`final_members.pt`), per-run logs and test files, parquet tables, smoke/parity/scratch/calibration runs and the integration pilot.
  The 40 per-run test files are kept locally and available on request; `results.json` holds every per-seed number.
- `experiments/own_replication/make_testset.py` and `experiments/step2_fixes/make_pool.py`: they need the earlier training pool, the D1 manifests and the margin code from earlier checkouts. Their outputs are copied (`test_throws.json`, `mixed_training_pool.npz`).
- The team shared-learner code (`ballcatch360/network.py`, `protocol.py`, `train.py`, `learner.py`, `visualize.py`), which imports `probly_rl` / `probly_contrib`, and the Step 3 run scripts that used it.
