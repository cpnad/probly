# Robotic Arm — Ball Catching

An experimental study of uncertainty-guided scenario selection in reinforcement learning using MuJoCo, DQN ensembles and probly.

The central question is whether an agent learns more effectively by training on scenarios where its predictions are most uncertain.

## Ongoing research

See the [December Research Plan](DECEMBER_PLAN.md)
for proposed experiments and research directions
leading up to the midterm presentation.

## Getting started

The project includes six trained models. No training is required to run the simulation.

Install [uv](https://docs.astral.sh/uv/) and Python 3.13, then run:

```sh
uv sync
./viewer.sh
```

### Viewer controls

| Key | Action |
|---|---|
| `1` | Random scenario selection |
| `2` | Uncertainty-guided scenario selection |
| `N` | Generate a new scenario |
| `C` | Switch physics conditions |
| Mouse | Camera controls |

Switching between policies replays the same scenario for direct comparison.

## Experiment

Two DQN ensembles are trained under matched candidate and probing conditions. The learning algorithm remains identical; only the selection of training scenarios differs.

| Configuration | Random | Uncertainty-guided |
|---|---:|---:|
| Candidates per round | 8 | 8 |
| Probe horizon | 16 | 16 |
| Ensemble members | 3 | 3 |
| Training steps per member | 750,000 | 750,000 |
| Selection criterion | Uniform random | Maximum epistemic uncertainty |

Both ensembles are initialized from scratch with matching weights across corresponding members. The frozen ensembles used for probing are refreshed every 50,000 training transitions per member.

```mermaid
flowchart TD
    A[Eight shared candidates] --> B[Ensemble probing]
    B --> C[Random selection]
    B --> D[Epistemic uncertainty]
    D --> E[Highest uncertainty]
    C --> F[DQN training]
    E --> G[DQN training]
```

## Environment

The robotic arm operates in a 360-degree workspace and attempts to intercept a free-flying ball with its cup.

- **Observation space:** 30 values
- **Action space:** 7 discrete actions
- **Physics:** randomized friction, restitution, observation noise and actuator disturbance
- **Learning algorithm:** Deep Q-Network

Evaluation is performed under three conditions: nominal, familiar randomized and unseen physics.

## Probly integration

The uncertainty adapter is implemented in `agents/uncertainty.py`.

```mermaid
flowchart LR
    A[Ensemble Q-values] --> B[Softmax]
    B --> C[Categorical sample]
    C --> D[probly.quantify]
    D --> E[Epistemic uncertainty]
```

The ensemble's Q-values are converted into categorical action preferences before uncertainty decomposition. The mean epistemic uncertainty across a candidate trajectory determines its selection score.

Probly is used for scenario selection before training, rather than modifying the DQN's action selection or reward function.

The project imports probly directly from the parent repository through an editable dependency.

## Results

Final evaluation after 750,000 training transitions per DQN, using 100 paired scenarios per physics condition.

| Condition | Random | Uncertainty-guided |
|---|---:|---:|
| Nominal | **87%** | 80% |
| Familiar | **79%** | 73% |
| Unseen | **76%** | 68% |
| Overall | **80.7%** | 73.7% |

### Training budget

| Metric | Random | Uncertainty-guided |
|---|---:|---:|
| Learning transitions | 2,250,000 | 2,250,000 |
| Gradient updates | 2,248,203 | 2,248,203 |
| Candidates probed | 711,360 | 726,976 |
| Total simulator transitions | 13,631,760 | 13,881,616 |

A total of 88,788 corresponding candidate batches were verified as identical.

### Observations

- **Learning performance:** Random selection learned faster and achieved higher final catch rates across all three conditions.
- **Selection bias:** Uncertainty-guided selection concentrated 64.9% of its choices in the highest trajectory-angle quartile, compared with 24.9% for random selection.
- **Trajectory diversity:** The effective number of selected trajectory IDs decreased from 9,456 to 5,187 under uncertainty-guided selection.
- **Movement:** The uncertainty-guided policy exhibited smaller joint-velocity changes, including when comparing scenarios successfully caught by both policies.
- **Uncertainty sensitivity:** Normalizing Q-value scale substantially reduced the measured epistemic uncertainty difference between ensembles.

These observations suggest that maximizing epistemic uncertainty does not necessarily maximize the usefulness of training scenarios.

Full evaluation data, learning curves and follow-up analyses are available in `results/`.

## Project structure

```text
robotic_arm_ball_catching/
├── environment/          MuJoCo model and physics
├── agents/               DQN, ensembles and uncertainty
├── scenario_selection/   Candidate generation and selection
├── checkpoints/          Trained models
├── analysis/             Experimental analyses
├── results/              Recorded data and figures
├── viewer.py
├── viewer.sh
├── evaluate.py
├── pilot.py
└── train.py
```

## Reproducing the experiment

### Evaluation

Evaluate the included checkpoints without retraining:

```sh
uv run python evaluate.py --output outputs/evaluation
```

Use a new output directory for subsequent evaluation runs.

### Analysis

```sh
uv run python -m analysis.selection_bias_analysis
uv run python -m analysis.episode_analysis
uv run python -m analysis.movement_and_q_scale
uv run python -m analysis.summarize_movement
uv run python -m analysis.q_scale_sensitivity
uv run python -m analysis.selection_uncertainty_history
```

The required experimental data and compressed selection logs are included.

### Training

Run the training sanity checks:

```sh
uv run python pilot.py
```

Train both ensembles from scratch:

```sh
uv run python train.py
```

The full experiment consists of 4.5 million learning transitions, excluding candidate probes. Checkpoint recovery is supported.

Generated outputs are stored in `outputs/` and excluded from version control.

## Limitations

The experiment compares one trained ensemble per method. Independent training repetitions are required to establish whether the observed differences generalize across training seeds.

Softmax-transformed Q-values represent action preferences rather than calibrated return probabilities. Their uncertainty estimates are sensitive to Q-value scale and temperature.

Although candidate and learning budgets are matched, total simulator interactions differ slightly due to varying episode lengths.

The repository includes final checkpoints and historical evaluation records, but excludes intermediate checkpoints and large resume files.

Training is supported on macOS and Linux. Exact numerical reproducibility across platforms and dependency versions is not guaranteed.

## Experimental setup

| Dependency | Version |
|---|---|
| Python | 3.13.5 |
| MuJoCo | 3.17.0 |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| Gymnasium | 1.4.0 |


The independent decaying scenario epsilon experiment uses the same protocol and
training budgets. Its scenario epsilon is based on each member's completed training
transitions and is logged with every selection. From `robotic_arm_ball_catching/`,
run the short pilot with `uv run python train_epsilon_decay.py --pilot`. The full
run is `uv run python train_epsilon_decay.py`. Outputs are kept in
`outputs/epsilon_decay_selection/` or `outputs/epsilon_decay_selection_pilot/`.

For the independent fixed scenario epsilon experiment, run `uv run python
train_epsilon.py --pilot` or `uv run python train_epsilon.py` from
`robotic_arm_ball_catching/`. The default scenario epsilon is 0.5 and can be
changed with `--scenario-epsilon`; action exploration is separate. Outputs are
stored in `outputs/epsilon_selection_pilot/` and `outputs/epsilon_selection/`.

### Raw Q-variance scenario selection

The independent `variance_selection` strategy ranks each candidate by probly's
population variance across the three members' raw Q-values, averaged over the
seven actions and the probe observations. It uses first-argmax ties and scenario
epsilon 0.0. Evaluation keeps `early_uncertainty` as the original entropy and
records `early_q_variance` separately; their values have different units.

From `robotic_arm_ball_catching/`, run the short pilot and audit with:

```sh
uv run python train_variance.py --pilot
uv run python -m analysis.audit_variance_pilot
```

The pilot is saved under `outputs/variance_selection/pilot/`. The full matched
run is started explicitly with `uv run python train_variance.py` and saves to
`outputs/variance_selection/`. Its configuration, checkpoints, per-candidate
selection logs, evaluation episodes, and timing accounts remain separate from
previous experiments. Resume files are trusted local Python pickle files and
should only be restored from a trusted source.
