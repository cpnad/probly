# BallCatch: a robot arm learns to catch, guided by its own uncertainty

A simulated robot arm (MuJoCo) holds a cup and learns to catch balls thrown at it from any direction.
At each step it picks one of 7 moves: turn left or right, reach out or pull in, go up or down, or stay.

## The result in one sentence

**When the robot, while learning, tries moves that look good or that its three networks disagree
on (UCB) instead of random moves, it later catches 3.5 percentage points more balls, and it did
better in all 10 training runs.**

![Catch rate per agent on familiar and unfamiliar physics](docs/images/catch_rate_per_arm.png)

The four agents (all trained with the same settings, for the same 150k steps):

- **A, DQN:** one neural network that scores each move. While learning, it sometimes tries a random move (ε-greedy).
- **B, ensemble + ε:** three networks instead of one. It also tries random moves (ε-greedy).
- **C, ensemble + UCB:** the same three networks. It tries the move that looks good *or* that the networks disagree on most (UCB). No random moves.
- **D, ensemble greedy:** the same three networks. It always picks the move that looks best. No exploring at all.

*Familiar physics (ID)*: test throws with the same physics as in training.
*Unfamiliar physics (OOD)*: test throws with changed contact, sensor and motor physics the robot never saw.

## Two attempts

We tried to use the robot's uncertainty in two ways.

```mermaid
flowchart LR
    subgraph A1["Attempt 1: pick the throws"]
        direction TB
        a1["Uncertainty picks which throws to train on"] --> a2["No gain over random throws (earlier study, different setup)"]
    end
    subgraph A2["Attempt 2: pick the moves"]
        direction TB
        b1["Uncertainty picks which moves to try (UCB)"] --> b2["95.34% vs 91.85% with random moves"]
        b2 --> b3["+3.5 percentage points"]
    end
```

**What this teaches:** where the uncertainty goes matters. Choosing what to practise on did not help.
Choosing what to *do* while learning did.

## How the agent works

```mermaid
flowchart LR
    obs["Robot sees arm and ball"] --> ens["3 Q-networks, built with Probly ensemble()"]
    ens --> mu["μ: average score per move"]
    ens --> sig["σ: how much the 3 networks disagree, from Probly"]
    mu --> ucb["UCB: pick the move with the highest μ + 2σ"]
    sig --> ucb
    ucb --> act["Move"]
    act --> rep["Replay memory: last 100k steps"]
    rep --> upd["Update all 3 networks"]
    upd --> ens
    upd -.->|every 450 updates| tgt["Copy to target networks"]

    classDef probly fill:#257de0,stroke:#1a5fae,color:#ffffff
    class ens,sig probly
```

Blue boxes are core Probly (this repository's `src/probly`):

- `probly.method.ensemble.ensemble(..., reset_params=True)` builds the 3 networks, each starting from different random weights.
- `TorchSample` + `SecondOrderVarianceDecomposition` give σ.

Some words used above:

- **Q-network:** a network that gives each of the 7 moves a score: how well it expects that move to turn out.
- **Replay memory:** a store of past steps. The networks learn from random handfuls of them, not only from the newest step.
- **Target network:** a copy of the networks that is refreshed only every 450 updates. The networks learn towards it, which keeps learning stable.

During testing, every agent simply picks the move with the highest μ. UCB is used only while learning.

My own code is in `ucb_ensemble_agent/` (8 files), plus the wiring in `setup/`, `training/` and
`evaluation/`. It uses nothing from `probly_rl`, `probly_contrib` or `vendor/`; import-guard tests in
`tests/` check this.

## Evidence

Test catch rate in %, mean of 10 training runs, 2,000 test throws (1,000 ID + 1,000 OOD):

| Agent | Overall | ID | OOD |
|---|---:|---:|---:|
| A · DQN | 89.35 | 94.66 | 84.05 |
| B · ensemble + ε | 91.85 | 94.98 | 88.72 |
| C · ensemble + UCB | **95.34** | **98.31** | **92.38** |
| D · ensemble greedy | 77.76 | 85.14 | 70.37 |

C minus B, for each training run (a *seed* is the random starting point of one run; B and C get the
same seed, so each pair is a fair match):

![C minus B per seed](docs/images/ucb_minus_epsilon_per_seed.png)

To regenerate both charts from `results.json`, run `python BallCatch/docs/make_readme_charts.py` from the repository root.

**Found twice:**

- First result, with the team's shared learner: **+3.2 pp** [97.5% CI +0.9, +5.5].
- Replication, with my own independent code on fresh test throws: **+3.5 pp** [95% CI +2.2, +4.8].

*pp* means percentage points. *CI* is the confidence interval: the range the true gain most likely lies in.
Both studies were pre-registered: the plan and the pass/fail rule were frozen before any run.

## Credit and limitations

**Credit**

- Osband et al., *Deep Exploration via Bootstrapped DQN* (2016): an ensemble of Q-networks for exploring.
- Osband et al., *Randomized Prior Functions for Deep Reinforcement Learning* (2018): the frozen random part added to each network.
- Chen et al., *UCB Exploration via Q-Ensembles* (2017). The UCB rule (μ + β·σ, here β = 2) is the one in the team pipeline and Daniel's DeepSea work.

**Limitations**

- **Simulation only.** One arm, one task, one training length (150k steps) and fixed settings (3 networks, β = 2), none tuned. Nothing was tested on a real robot.
- **Same author, same throw generator.** The replication uses new code and new test throws, but the same person, environment, training throws and throw generator. It is not an independent team.
- **Modest effect.** The gain is a few points on a catch rate already above 90%. Agent D, which never explores, became unstable in 2 of 10 runs, so the large C − D gap is partly about that.

## How to look at it yourself

### The dashboard

Download `results/02_ucb_exploration_replication/dashboard.html` (on GitHub: open the file, then
"Download raw file") and open it in any browser. It is a single offline file.

The full write-ups are `results/02_ucb_exploration_replication/report.md` (replication) and
`results/01_ucb_exploration_first_result/report.md` (first result).

### Run the tests

Python 3.13; the versions used are in `requirements.txt`. From the repository root:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r BallCatch/requirements.txt
python -m pytest BallCatch/tests                       # 34 tests
```

### Reproduce

```bash
python BallCatch/evaluation/check_test_throws.py       # re-draws the 2,000 frozen test throws
OMP_NUM_THREADS=1 python BallCatch/training/reproduce_one_run.py /tmp/ballcatch_repro
```

The second command retrains agent B, seed 630001 (150k steps, 1 thread, about 4 minutes). It checks
that the final weights are bit-identical to the frozen run (sha256 in
`results/02_ucb_exploration_replication/final_weights_sha256.json`). Expect bit-identity only with the
same library versions on the same kind of machine (here: Apple silicon, macOS).

To redo everything:

1. Copy `results/02_ucb_exploration_replication/prereg/` to `ROOT/prereg`.
2. Run `training/run_replication.py main ROOT`, then `training/run_replication.py test ROOT`.
3. Run `evaluation/analyze_replication.py ROOT` and `evaluation/make_dashboard.py ROOT`.

`results.json` holds every per-run number. `results/NAME_MAP.md` maps every file here to its frozen original.
