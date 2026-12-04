# LunarLander RL Practicum

This practicum studies how uncertainty-guided exploration affects learning and landing in discrete Gymnasium LunarLander-v3. It compares uniform random exploration, Probly ensemble disagreement, and a risk-aware extension while keeping the training reward, network, optimizer, and interaction budget fixed.

## Architecture

Each agent is an ensemble of three independently initialized CPU PyTorch DQNs with dimensions 8 → 64 → 64 → 4 and ReLU hidden layers. Members share a 100,000-transition FIFO replay buffer and draw independent batches of 64. Each member has its own Adam optimizer and target network. The paired experiments use Adam at 0.0005, discount 0.99, Smooth L1 loss, and a target copy every 5,000 environment steps. Both termination and truncation mask the next-state target.

A seeded epsilon draw controls when exploration occurs. In the paired comparison, epsilon is `max(0.05, 0.995 ** (steps / 500))`. The greedy branch and evaluation choose the action with the highest ensemble mean Q. The Probly estimator in [the parent experiment](../uncertainty/ensemble.py) provides the mean and population standard deviation of each action's Q estimates.

| Strategy | Action on the exploration branch |
| --- | --- |
| Random (`random`) | Sample a uniformly random discrete action. |
| Probly (`disagreement`) | Choose the largest ensemble Q standard deviation. |
| Risk-Aware Probly (`risk_aware`) | Maximize `tanh((Qmean - max(Qmean)) / 25) + tanh(Qstd / 25) - 2 × risk`. |

The risk proxy averages three clipped terms in LunarLander observation units. It scores downward speed relative to 0.40, absolute projected tilt relative to 0.60, and projected distance beyond `abs(x) = 0.70` relative to the remaining 0.30. The descent and tilt terms are weighted by `clip(1 - height / 0.30, 0, 1)`. The main engine changes estimated vertical speed by `0.06 × cos(angle)` and lateral speed by `-0.06 × sin(angle)`. Side engines shift lateral speed by ±0.02 and projected tilt by ∓0.08. The projection uses a multiplier of 0.30 on lateral and angular velocity. This is a heuristic score in [0, 1], with no novelty bonus. Lowest action index breaks ties. The [trainer](train_ensemble_dqn.py) logs each action's score components on risk-aware exploratory steps.

## Setup and commands

Use Python 3.13 from the Probly repository root. The full comparison ran on arm64 macOS with Gymnasium 1.4.0, Box2D 2.3.10, PyTorch 2.10.0, NumPy 2.5.5, and Matplotlib 3.11.2. The outcome instrumentation expects Gymnasium 1.4.0.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e . gymnasium==1.4.0 box2d==2.3.10 pygame-ce==2.5.8 torch==2.10.0
cd experiments/rl_uncertainty/lunarlander_practicum
mkdir -p runs

python -m unittest test_ensemble_dqn test_controlled_ensemble
python run_risk_aware_comparison.py runs/risk-smoke --smoke
python run_risk_aware_comparison.py runs/risk-full --dry-run
python run_risk_aware_comparison.py runs/risk-full --full
```

Use a new output path for each run. The smoke run trains all three modes for 128 steps and evaluates two checkpoints with wind disabled and enabled. The full run trains 30 agents for 200,000 environment interactions each. On the recorded one-thread CPU setup it took about 89 minutes. Run logs record seed pairs, checkpoint hashes, diagnostic action scores, and raw evaluation episodes. Keep generated artifacts under `runs/`.

```bash
# One risk-aware agent and a single-model DQN smoke baseline
python train_ensemble_dqn.py runs/risk-single --mode risk_aware --seed 20 --steps 128 --checkpoint-interval 64
python run_baseline.py runs/dqn-smoke --init --smoke
python run_baseline.py runs/dqn-smoke --seed 0
```

The [trainer tests](test_ensemble_dqn.py) cover the action selection branches, the risk proxy, checkpoint integrity, and output isolation. The [controlled comparison tests](test_controlled_ensemble.py) cover the shared schedule and diagnostics. The older controlled-probe runner requires historical probe inputs and model checkpoints kept with the original local runs.

## Completed experiments

| Study | Design | Finding |
| --- | --- | --- |
| [Single-model DQN confirmation](results/standard_dqn_metrics.csv) | Five training seeds, 200,000 steps each, 50 held-out resets per final agent and scenario | Mean return 11.6 in standard conditions and −19.3 with wind. Training-seed variability was large. |
| [Paired epsilon smoke](results/epsilon_smoke/comparison.csv) | Three paired seeds per multiplier, up to 512 steps, two evaluation resets per checkpoint | The ranking changed between checkpoints. |
| [Controlled Random vs. Probly](results/controlled_probly/aggregate.csv) | Ten paired seeds 10–19, 200,000 steps, 50 held-out resets per scenario | Standard final return was 123.6 for Random and 32.7 for Probly. Probly had more timeouts in standard conditions. |
| [Random vs. Probly vs. Risk-Aware](results/risk_aware/aggregate.csv) | Ten paired seeds 20–29, 200,000 steps each, four checkpoints, 24 validation resets and 50 held-out resets per scenario | Random led on final return in both scenarios. Risk-Aware had the highest crash rate under wind. |

### Risk-aware comparison

The two wind scenarios shared validation resets 7000–7023 and held-out resets 8000–8049 across all three strategies. The final checkpoint was fixed in advance. Wind used power 15.0 and turbulence 1.5. The primary metric was mean held-out return without wind at 200,000 steps.

![Color learning curves and normalized area under the curve by experimental arm](results/risk_aware/learning_and_auc.png)

*Normalized AUC is the trapezoidal area under the validation curve between 50,000 and 200,000 steps, divided by the interval width. Risk-Aware trailed Random by 28.7 return points without wind and 73.5 with wind. Its AUC difference relative to Probly was inconclusive in both scenarios.*

![Color end-of-training return, landing, crash, and hover-timeout charts](results/risk_aware/test_outcomes.png)

*Risk-Aware reduced the observed hover-timeout rate versus Probly without wind by 21.2 percentage points. The paired 95% t interval crossed zero. With wind, Risk-Aware had 39.2% crashes and all strategies had zero hover-timeouts.*

| Scenario | Strategy | Return | Landings | Crashes | Hover-timeouts |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Random | 129.0 | 61.0% | 0.6% | 25.2% |
| Standard | Probly | 0.5 | 6.4% | 0.0% | 83.2% |
| Standard | Risk-Aware | −36.6 | 3.0% | 2.8% | 62.0% |
| Wind | Random | 111.5 | 59.8% | 10.6% | 0.0% |
| Wind | Probly | 13.6 | 32.6% | 12.4% | 0.0% |
| Wind | Risk-Aware | −100.0 | 9.6% | 39.2% | 0.0% |

Without wind, the paired Risk-Aware return difference was −165.6 points versus Random (95% t interval −230.8 to −100.5) and −37.2 points versus Probly (−67.1 to −7.3). The observed hover reduction did not coincide with better landings or return. A crash counts body contact. Out-of-bounds endings are recorded separately. Hover-timeouts count a subset of time-limited episodes with low motion and very little ground contact near the end. See the [seed-level metrics](results/risk_aware/metrics.csv), [AUC data](results/risk_aware/learning_speed.csv), and [paired effects](results/risk_aware/paired_effects.csv). The full comparison checked 8,760 evaluation records.

## Ongoing and planned investigations

No runs are active in this snapshot. Planned work includes checking proxy scores against actual short-horizon outcomes, isolating the risk penalty from the uncertainty bonus, and confirming any improved candidate with fresh training and evaluation seeds. The current evidence applies to this proxy, these fixed weights, and the 200,000-step training budget.
