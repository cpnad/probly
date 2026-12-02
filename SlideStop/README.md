# 3v3 physical sliding with probly-guided reinforcement learning

This project adds a trained Q-ensemble and uncertainty-driven exploration to the existing
three-blue / three-grey physical sliding task. It uses **probly 0.9.1** directly;
uncertainty is inside the reinforcement-learning data collection loop, not an offline
landing-position predictor.

## What probly does

1. `probly.method.ensemble.ensemble` constructs five independently initialized Q networks.
2. Each member learns a bootstrapped Bellman target from actual simulator transitions,
   using its own target network and a fixed Bernoulli training mask stored per transition.
3. `probly.representer.representer(...).predict(...)` produces a sample representation.
4. `SecondOrderVarianceDecomposition(...).epistemic` supplies the per-action variance.
5. After the first 30% of training, `ens_ucb` selects `argmax(mean_Q + beta * sqrt(variance))`.
6. The chosen physical shot generates the next replay-buffer transition, which updates
   the ensemble. Thus uncertainty changes the experiences on which the model trains.

The ensemble variance is an epistemic uncertainty proxy, not a calibrated guarantee or a
measurement of physical randomness. No randomized prior functions are included in this pilot.

## Environment and comparison

- PyBullet simulates actual tool contact, free sliding and puck collisions.
- Robot positioning and joint-level execution remain scripted. RL selects shot parameters.
- One environment transition is a full shot; an episode normally has three shots.
- Observations: 39 values including puck positions, shot index and past shot outcomes.
- Grey starting positions are random and observed; friction and restitution are fixed.
- Grey pucks are passive objects, not a separately trained opponent.
- Reward is the original terminal blue-minus-grey curling score in [-3, 3]. No reward shaping.
- All methods use the same 9 angles x 5 speeds = 45 discrete physical commands.
  Angles span -16 to +16 degrees; tool speed spans 0.55 to 0.95 m/s.
- `dqn`: one Q network with epsilon-greedy exploration.
- `ens_eps`: five probly members; epsilon-greedy on the mean Q.
- `ens_ucb`: same five-member method, switches from epsilon-greedy to UCB at 30% of budget.
  The name means **switched UCB**, not UCB from the first transition.
- Test all trained policies greedily on mean Q, without exploration bonus.
- Identical interaction budgets do not mean identical computation: five members cost more.

## Run

Use Python 3.12. Open a terminal in this project directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
python test_learning.py
```

`requirements.txt` lists the direct dependencies. `environment-lock.txt` records the versions
used for the delivered experiment; it is not a cross-platform lockfile. A fresh installation
on another machine has not been validated. PyBullet includes the robot assets via `pybullet_data`.
If pip cannot build PyBullet on your platform, a Python 3.12 conda environment with PyBullet
from conda-forge is an alternative; install the remaining dependencies in that environment.

You can inspect the included [results](RESULTS.md) and use the saved models without retraining.

Watch a saved policy:

```bash
python watch_probly.py results/batch_ens_ucb_7/ens_ucb_seed7/model.pt --episodes 3
```

In this project directory, reproduce the pilot (9 independent processes):

```bash
python run_experiments.py --steps 1200 --eval-episodes 30 --workers 9
```

Each process owns its own PyBullet connection. Lower `--workers` for machines with fewer cores
or limited memory. Re-running overwrites the corresponding result folders.

For a single longer run, write to a new directory to preserve the pilot:

```bash
python train_probly.py --steps 10000 --seeds 7 --variants ens_ucb --eval-episodes 100 --output results_long
```

Add `--headless` for a terminal-only reproduction of scores. `model.pt` contains member
weights and configuration for inference, not optimizer/replay state for exact training resume.

Learning-invariant checks (terminal targets, bootstrap masks and probly statistics):

```bash
python test_learning.py
```

The completed validation also included a 66-shot end-to-end smoke run for each variant and
checkpoint reload reproducing its two held-out scores. Smoke scores are deliberately excluded
from the reported pilot results.

## Results and limitations

Read `RESULTS.md` after the experiment completes. Full episode-level data, models and action
audit trails are under `results/`. `comparison.png` distinguishes exploratory training returns
from held-out greedy evaluation.

This is a pilot with three independent training seeds. Do not treat 90 evaluated episodes per
method as 90 independent training runs. Higher mean scores alone do not establish statistical
significance. No advantage over continuous-action PPO is claimed by this experiment.

The accompanying `train_three_vs_three.py` remains the original PPO implementation and provides
the physical Gymnasium wrapper. The base `slide_stop_demo.py` is a required simulator dependency.
The older multi-slide environment and standalone landing predictor are not required.

## Relation to the Deep Sea project

The experiment design follows the same broad question as
https://github.com/cpnad/probly/tree/deepsea/deepsea_rl : can Q-value uncertainty guide useful
exploration? This is a separate implementation adapted to physical 3v3 sliding. It does not
copy their experimental scores or claim to reproduce their Deep Sea benchmark. Their full
project also includes additional environments, prior functions and stronger baselines absent here.
