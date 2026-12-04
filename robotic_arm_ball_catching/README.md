# robotic_arm_rl

A MuJoCo robotic arm learns to catch falling balls with DQN. This project compares random scenario selection with epistemic uncertainty-guided scenario selection under matched candidate and probing budgets.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and Python 3.13, then from the project directory:

```sh
uv sync
./viewer.sh
```

The first command installs the pinned probly fork and other dependencies into `.venv`. The viewer uses the six included 750,000-step checkpoints. On macOS `viewer.sh` uses MuJoCo's `mjpython`; on Linux it uses Python and requires a working graphical display and OpenGL. Headless evaluation does not require the viewer.

## Viewer controls

Press **1** for random scenario selection, **2** for uncertainty-guided scenario selection, **N** for a new scenario, and **C** to cycle nominal, familiar and unseen physics. Switching methods replays the same scenario. MuJoCo's mouse camera controls also work. Run `./viewer.sh --seed 123` to choose a starting seed.

## Research question and experiment

Does selecting training scenarios with higher ensemble epistemic uncertainty improve held-out catches compared with random selection, when scenario availability and probing are matched? Both methods train three DQNs from paired initial weights. At each selection they generate the same eight candidate specifications by member, stage and round, and probe each for up to 16 greedy ensemble decisions. The random method selects uniformly; the guided method selects the highest mean epistemic score. Ensembles are frozen during each stage and refreshed from their own method's checkpoint between stages. Each DQN receives 750,000 training transitions. Trailing rounds need not match when episode lengths differ. Simulator probing transitions are counted separately from learning transitions.

## Environment and architecture

The MuJoCo arm moves its cup around the full circle to intercept a free-flying ball. Its observation has 30 values; the seven discrete actions rotate clockwise or counterclockwise, extend, retract, raise, lower, or stay.

## Project structure

- `viewer.py`, `evaluate.py`, `pilot.py`, `train.py`: entry points.
- `environment/`: MuJoCo model, ball-catching dynamics and physics randomization.
- `agents/`: DQN, replay, frozen ensemble inference and the probly adapter.
- `scenario_selection/`: trajectory pool, paired candidates, probing, selection and held-out scenarios.
- `checkpoints/`: the six final pretrained DQNs, grouped by method.
- `analysis/`: reproducible selection, movement and Q-scale analyses.
- `results/`: recorded evaluation data, accounting, logs and analysis inputs. `baseline` means random selection; `probly` means uncertainty-guided selection. `outputs/` is generated locally and ignored by Git.

## Probly integration

`agents/uncertainty.py` softmaxes each ensemble member's Q-values into categorical action preferences, then calls the installed probly package's `quantify` for the uncertainty decomposition. These preferences are not calibrated return probabilities. Both methods use probly for evaluation; only uncertainty-guided selection uses it to select training scenarios. Q-value scale and softmax temperature affect the score. The dependency is pinned to fork commit `c17d796f33c64c6e859f90c41d9a067c3eea3649`; replace that source with the group's integrated package when integrating this project.

## Final results

At 750,000 transitions, out of 100 paired scenarios per physics condition, random versus uncertainty-guided catches were **87 vs 80 nominal**, **79 vs 73 familiar**, and **76 vs 68 unseen**. Paired guided-minus-random catch differences were −7, −6 and −8 percentage points respectively; recorded paired bootstrap 95% intervals were [−13, −3], [−12, −1] and [−15, −1] points. See `results/matched_scenario_selection/evaluation_750000/` for the episode CSV, full metrics and figures. This compares one trained ensemble per method, not independent replications of the entire training run.

The matched-selection analysis found guided selection concentrated 64.9% of matched selections in the highest trajectory-angle quartile, versus 24.9% for random selection. The effective number of selected pool indices was about 5,187 versus 9,456, indicating reduced trajectory diversity in this measure. Movement analysis found lower mean joint-velocity change for the guided policy in all three conditions. Scaling each method's initial Q-values by its own pooled centered action RMS changed mean epistemic scores from 0.0169 and 0.0305 to 0.0475 and 0.0485, respectively. This sensitivity does not establish that scale alone explains the original difference; preference geometry also differs.

## Evaluation and analysis

```sh
.venv/bin/python evaluate.py --output outputs/evaluation
.venv/bin/python -m analysis.selection_bias_analysis
.venv/bin/python -m analysis.episode_analysis
.venv/bin/python -m analysis.movement_and_q_scale
.venv/bin/python -m analysis.summarize_movement
.venv/bin/python -m analysis.q_scale_sensitivity
.venv/bin/python -m analysis.selection_uncertainty_history
```

Run from the project root. Evaluation uses the original 100 scenarios per condition and refuses to overwrite an existing `episodes.csv` or `summary.json`; choose a fresh output directory for another run. Analysis outputs are written to `outputs/analysis`; some summaries use the preserved original intermediate arrays and CSVs. The selection analysis reads the six losslessly compressed `.jsonl.gz` logs directly. For manual inspection, for example: `gzip -dc results/matched_scenario_selection/probly/member_0/selections.jsonl.gz | head`. Historical data retain their original labels and plots.

## Training from scratch

```sh
.venv/bin/python pilot.py
.venv/bin/python train.py
```

The pilot trains six fresh agents for two 800-transition stages, evaluates them and audits matching, probing, accounting and resume behavior. It must pass before full training starts. The full command runs 15 stages of 50,000 transitions per agent and resumes from `outputs/training/`; it can require many hours and substantial disk space. `outputs/pilot/` is separate. To start over, move or remove the appropriate generated directory; neither command modifies published checkpoints or evidence. Training uses POSIX `fcntl` locks and is supported on macOS and Linux, not Windows as currently written.

## Limitations and provenance

The source experiment used Python 3.13.5, MuJoCo 3.17.0, NumPy 2.5.5, PyTorch 2.15.0 and the pinned probly revision. Exact floating-point and simulator results may vary by platform or dependency version. The final checkpoints and complete selection logs are included, but intermediate and initial model checkpoints and large resume files are excluded. Therefore, the original initialization weight equality is preserved as recorded hashes and audit results, but cannot be independently rechecked from initial weights; historical-stage inference and reconstruction of learning curves from models cannot be rerun without the original intermediate checkpoints. Saved stage summaries and final figures remain available. Historical analyses retain legacy labels in their input data and some textual output. Recorded data retain original labels and source identifiers for provenance; the directory `results/analysis` corresponds to the original follow-up analysis data.
