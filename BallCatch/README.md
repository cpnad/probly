# BallCatch

A simulated robot arm learns to catch balls, and uses Probly to notice where it is unsure.

## 👉 [Open the dashboard](https://claude.ai/artifact/4m5ERXjJCw2H2Mfsqq1LH5)

The dashboard explains the idea, the two attempts and all results in plain words.

**In one line:** when the robot tries the moves it is unsure about while learning (UCB, using
Probly's uncertainty), it catches 3.5 percentage points more balls than with random exploring,
in all 10 training runs.

## Run it yourself

    python3 -m venv .venv && source .venv/bin/activate
    pip install -e . && pip install -r BallCatch/requirements.txt
    pytest BallCatch/tests -q

## What's where

- `ucb_ensemble_agent/`: the robot's learning agent
- `environment/`: the robot simulation
- `training/`, `evaluation/`, `setup/`: how it was trained and tested
- `results/`: reports and result files

Method: Osband et al. 2016/2018, Chen et al. 2017.
