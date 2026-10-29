# BallCatch: uncertainty-guided exploration for a ball-catching robot arm

## What the robot does

A simulated robot arm (MuJoCo) holds a cup and has to catch balls thrown at it from any direction
around it (360°). At each step it picks one of 7 moves: turn clockwise or counterclockwise, extend or
retract, raise or lower, or stay. A throw counts as caught when the ball stays on the cup floor for
several frames. Test throws come in two kinds: **ID**, with the
physics seen in training, and **OOD**, with unseen contact, sensor and actuator perturbations.

## The question

The agent is an ensemble of 3 Q-networks, so it knows how much its members disagree (σ). Does it
learn a better catcher when it explores where it is uncertain (UCB: pick the action with the highest
μ + 2σ), instead of exploring at random (ε-greedy) on the same ensemble?

## The result

**UCB with Probly σ beats ε-greedy on the same ensemble by +3.5 percentage points in test catch rate
[95% CI +2.2, +4.8], winning in 10/10 seeds, replicated with independent code on fresh test throws.**
Details: `results/02_ucb_exploration_replication/report.md`. The first result, with the team's shared
learner, is in `results/01_ucb_exploration_first_result/` (+3.2 pp [97.5% CI +0.9, +5.5]).

## What is mine and what is core Probly

- **My code:**
  - `ucb_ensemble_agent/` (8 files): the ensemble DQN, replay buffer, randomized priors, ε-greedy / UCB / greedy action rules and training loop.
  - The experiment wiring in `setup/`, `training/` and `evaluation/`.
  - The cup-geometry fix in `environment/`. The environment itself comes from our team branch.
- **Core Probly** (this repository's `src/probly`), used in `ucb_ensemble_agent/probly_uncertainty.py`:
  - `probly.method.ensemble.ensemble(..., reset_params=True)` builds the members.
  - `TorchSample` + `SecondOrderVarianceDecomposition` give σ.
- **Nothing** from `probly_rl`, `probly_contrib` or `vendor/`. Four import-guard tests in `tests/` enforce this.

## Credit

- The method follows Osband et al., *Deep Exploration via Bootstrapped DQN* (2016), and Osband et al., *Randomized Prior Functions for Deep Reinforcement Learning* (2018).
- It also follows Chen et al., *UCB Exploration via Q-Ensembles* (2017).
- The UCB rule (μ + β·σ) is the one in the team pipeline and Daniel's DeepSea work.

## Open the dashboard

Open `results/02_ucb_exploration_replication/dashboard.html` in any browser. It is a single offline
file with no external assets. On GitHub, download the raw file first.

## Reproduce

Python 3.13; the versions used are in `requirements.txt`. From the repository root:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r BallCatch/requirements.txt
python -m pytest BallCatch/tests                       # 34 tests
python BallCatch/evaluation/check_test_throws.py       # re-draws the 2,000 frozen test throws
OMP_NUM_THREADS=1 python BallCatch/training/reproduce_one_run.py /tmp/ballcatch_repro
```

The last command retrains arm B, seed 630001 (150k transitions, 1 thread, about 4 minutes). It
checks that the final weights are bit-identical to the frozen run: sha256 in
`results/02_ucb_exploration_replication/final_weights_sha256.json`. Bit-identity is only expected
with the same library versions on the same kind of machine (here: Apple silicon, macOS).

To redo everything:
1. Copy `results/02_ucb_exploration_replication/prereg/` to `ROOT/prereg`.
2. Run `training/run_replication.py main ROOT`, then `training/run_replication.py test ROOT`.
3. Run `evaluation/analyze_replication.py ROOT` and `evaluation/make_dashboard.py ROOT`.

The feasible-throw metric uses the movement margins stored in the test manifest
(`privileged_margin_s` in `prereg/test_throws.json`); the margin code is not part of this folder.
Per-run test files are kept locally and available on request; results.json contains every per-seed number.
`results/NAME_MAP.md` maps every file here to its frozen original.

## Limitations

- **Simulation only:** one arm, one task, one training budget (150k transitions) and fixed settings (3 members, β = 2), with no tuning. Nothing was tested on hardware.
- **Same author and same throw generator:** the replication uses independent code and fresh test throws, but the same author, environment, training pool and throw generator. It is not an independent team.
- **Modest effect:** the gain is a few percentage points on a catch rate already above 90%, and UCB is used only while training; testing is greedy on μ. The no-exploration control (D) became unstable in 2 of 10 seeds.
