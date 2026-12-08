# Validation of the shared-agent update

The SlideStop and Deep Sea experiments use the same agents.py and train_probly.py through envs.py. Each task trains fresh weights. Existing experimental data and checkpoints are included intentionally as research artifacts.

## Checks

- Eight learning and extraction regression tests passed using the experiment Python 3.12 environment.
- The compatibility exports Agent, network and ACTIONS remain available from train_probly.py; automatic unused-import cleanup had removed them, so they are now explicit re-exports.
- Historical source snapshots are retained byte-for-byte; Git attributes preserve their recorded line endings for hash verification.
- Full repository check `uv run prek run --all-files` was executed and did not pass completely. Ruff reports remaining style, annotation and documentation issues in experiment scripts and other repository files. The repository type checker reports 55 diagnostics, including Windows fcntl platform errors in src/probly_benchmark/active_learning.py. Historical snapshots intentionally retain original formatting. No hooks or repository lint policies were disabled.
- This branch update is not a claim that repository-wide CI is green. No changes to shared src/ library code are included.

## Deep Sea comparison

At 10,000 steps per seed (7, 17, 27), ordinary DQN solved 1/3 seeds; ensemble epsilon-greedy and ensemble UCB each solved 3/3. These runs validate shared implementation reuse on this task, but do not establish an additional final-policy advantage of UCB. See results_deepsea_shared_probly_20261208/COMPARISON.md.
