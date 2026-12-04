# Research Plan — Uncertainty-Guided Scenario Selection

## Objective

Investigate how epistemic uncertainty can be used to select informative training scenarios in reinforcement learning without negatively affecting training diversity, learning efficiency or generalization.

The robotic arm serves as an experimental environment for exploring different scenario-selection strategies. The long-term objective is to identify functionality that could be generalized and integrated into probly.

## 1. Current state

The current implementation compares two scenario-selection strategies:

- Random scenario selection.
- Maximum epistemic uncertainty selection using probly.

Both methods receive eight candidate scenarios per selection round, probe each candidate with a frozen DQN ensemble and train on one selected scenario.

Each method consists of three DQNs trained from scratch for 750,000 transitions per member.

### Current training pipeline

```mermaid
flowchart TD
    A[Generate 8 candidate scenarios] --> B[Probe candidates with frozen ensemble]
    B --> C[Random selection]
    B --> D[Maximum epistemic uncertainty]
    C --> E[Standard DQN training]
    D --> E
    E --> A
```

The uncertainty-guided strategy changes the selection of training scenarios, not the underlying DQN learning algorithm.

### Current results

| Metric | Random | Uncertainty-guided |
|---|---:|---:|
| Nominal catch rate | 87% | 80% |
| Familiar catch rate | 79% | 73% |
| Unseen catch rate | 76% | 68% |
| Training transitions | 2,250,000 | 2,250,000 |
| Total simulator transitions | 13,631,760 | 13,881,616 |
| High-angle trajectory selection | 24.9% | 64.9% |
| Effective trajectory diversity | 9,456 | 5,187 |

### Main observations

- Maximum uncertainty selection did not improve catching performance.
- Uncertainty-guided selection disproportionately selected high-angle trajectories associated with greater difficulty.
- The effective diversity of selected training trajectories decreased by approximately 45%.
- The uncertainty-guided policy exhibited smaller joint-velocity changes.
- Softmax-based uncertainty estimates were sensitive to the scale of the Q-values.
- Uncertainty quantification introduced additional computational overhead.

These observations raise the question of whether the most uncertain scenario is necessarily the most useful scenario to learn from.

## 2. Research directions

```mermaid
flowchart TD
    A[Current findings] --> B[Selection strategy]
    A --> C[Uncertainty measurement]
    A --> D[Training diversity]

    B --> E[Fixed epsilon-greedy]
    B --> F[Decaying epsilon-greedy]
    C --> G[Alternative uncertainty measures]
    D --> H[Diversity-aware selection]

    E --> I[Controlled experimental comparison]
    F --> I
    G --> I
    H --> I

    I --> J[Potential reusable probly functionality]
```

Four experimental directions are proposed for the period leading up to the midterm presentation.

## 3. Experiment 1 — Fixed epsilon-greedy scenario selection

**Research question:** Can combining random and uncertainty-guided scenario selection improve learning while maintaining training diversity?

Following the suggestion raised during the group discussion, epsilon-greedy exploration could also be applied at the scenario-selection level.

Instead of always choosing the most uncertain candidate:

- With probability epsilon, select a random candidate.
- With probability 1 − epsilon, select the candidate with the highest epistemic uncertainty.

```mermaid
flowchart TD
    A[8 candidate scenarios] --> B[Scenario selection]
    B -->|epsilon| C[Random candidate]
    B -->|1 - epsilon| D[Most uncertain candidate]
    C --> E[Standard DQN training]
    D --> E
```

### Possible configurations

| Scenario epsilon | Random selection | Uncertainty selection |
|---|---:|---:|
| 1.00 | 100% | 0% |
| 0.75 | 75% | 25% |
| 0.50 | 50% | 50% |
| 0.25 | 25% | 75% |
| 0.00 | 0% | 100% |

The two endpoints have already been evaluated. The initial proposed experiment is epsilon = 0.5.

### Hypothesis

Random selection may preserve broader coverage of training scenarios, while uncertainty-guided selection may expose the agent to experiences where the ensemble disagrees.

### Evaluation

- Catch success rate.
- Learning speed.
- Trajectory diversity.
- Selection distribution.
- Computational cost.

The existing action-level epsilon-greedy exploration within DQN remains unchanged.

**Status:** Proposed.

## 4. Experiment 2 — Decaying epsilon-greedy scenario selection

**Research question:** At which stage of training does uncertainty become useful for scenario selection?

At the beginning of training, the DQN ensemble consists of randomly initialized networks. Their disagreement may not yet provide meaningful information about the environment.

An alternative strategy is to begin with random scenario selection and gradually increase the influence of uncertainty.

### Proposed schedule

| Training stage | Random selection | Uncertainty selection |
|---|---:|---:|
| 0–50k | 100% | 0% |
| 150k | 80% | 20% |
| 250k | 60% | 40% |
| 350k | 40% | 60% |
| 500k–750k | 25% | 75% |

This is an initial proposed schedule rather than a finalized configuration.

### Hypothesis

Introducing uncertainty after the agent has acquired basic task knowledge may produce more informative scenario rankings than relying on uncertainty from randomly initialized networks.

Maintaining a minimum probability of random selection may also prevent excessive concentration on particular trajectories.

### Evaluation

- Early-stage learning performance.
- Evolution of epistemic uncertainty.
- Final catching performance.
- Training diversity.
- Comparison against fixed epsilon.

**Status:** Proposed.

## 5. Experiment 3 — Alternative uncertainty measurements

**Research question:** How does the choice of uncertainty measure influence scenario ranking and selection?

The current implementation applies softmax to the Q-values of each ensemble member before using probly's entropy-based uncertainty decomposition.

However, the previous analysis showed that the resulting epistemic uncertainty estimates are sensitive to Q-value scale.

### Candidate methods

| Method | Description |
|---|---|
| Entropy decomposition | Current softmax-based uncertainty calculation |
| Raw Q-value variance | Disagreement between estimated action values |
| Normalized Q-value decomposition | Entropy decomposition with adjusted Q-value scale |
| Action-vote disagreement | Disagreement between the preferred actions of ensemble members |

```mermaid
flowchart TD
    A[Ensemble Q-values] --> B[Entropy decomposition]
    A --> C[Q-value variance]
    A --> D[Normalized decomposition]
    A --> E[Action-vote disagreement]
    B --> F[Compare scenario rankings]
    C --> F
    D --> F
    E --> F
```

### Experimental approach

First, compare the uncertainty measurements using existing trained checkpoints and identical candidate scenarios.

Investigate whether the different methods identify the same scenarios as uncertain and whether their scores are associated with scenario difficulty or failure.

Based on these observations, select one alternative uncertainty measure for a controlled training experiment.

### Hypothesis

Different uncertainty representations may produce different scenario rankings and consequently different training distributions.

### Evaluation

- Agreement between scenario rankings.
- Sensitivity to Q-value scale.
- Association with scenario difficulty.
- Failure-prediction performance.
- Computational overhead.
- Subsequent learning performance, if retraining is performed.

This direction may be particularly relevant to developing reusable Q-value uncertainty functionality in probly.

**Status:** Proposed.

## 6. Experiment 4 — Diversity-aware uncertainty selection

**Research question:** Can uncertainty-guided scenario selection be combined with an explicit mechanism for maintaining training diversity?

The current strategy selects the candidate with maximum epistemic uncertainty without considering how frequently similar scenarios have already been selected.

The follow-up analysis showed a strong concentration toward high-angle trajectories.

### Proposed approach

Combine two selection criteria:

1. Epistemic uncertainty of the candidate.
2. Representation of similar scenarios in the training history.

A simple initial implementation could group trajectories according to their interception angles and prioritize underrepresented groups.

```mermaid
flowchart TD
    A[Candidate scenarios] --> B[Uncertainty score]
    A --> C[Trajectory diversity score]
    D[Training history] --> C
    B --> E[Combined selection score]
    C --> E
    E --> F[Select training scenario]
    F --> G[DQN training]
    G --> D
```

### Hypothesis

Explicitly maintaining trajectory diversity may reduce the selection bias observed in maximum uncertainty selection while preserving the potential benefits of uncertainty-guided learning.

### Evaluation

- Trajectory-angle distribution.
- Number of unique selected trajectories.
- Effective trajectory diversity.
- Catch success rate across difficulty levels.
- Generalization to unseen physics.

**Status:** Proposed.

## 7. Additional research possibilities

The following directions may be considered depending on the results of the initial experiments.

| Direction | Description |
|---|---|
| Moderate uncertainty selection | Select candidates with intermediate rather than maximum uncertainty |
| Learning-potential selection | Prioritize scenarios based on estimated learning progress or TD error |
| Candidate pool size | Investigate the effect of selecting from different numbers of candidates |
| Probe horizon | Investigate how much trajectory information is required for useful uncertainty estimation |
| Computational efficiency | Benchmark batched and Torch-native uncertainty quantification |
| Uncertainty-guided action selection | Apply uncertainty during action selection rather than scenario selection |
| Generalized scenario selector | Extract environment-independent scenario-selection functionality |

These are optional extensions rather than experiments that must be completed before the midterm.

## 8. Experimental methodology

To maintain comparability, the following components should remain unchanged unless they are the specific subject of investigation:

- MuJoCo environment and reward function.
- Observation and action spaces.
- DQN architecture and hyperparameters.
- Number of ensemble members.
- Candidate generation distribution.
- Number of candidates per selection round.
- Maximum probing horizon.
- Training budget.
- Frozen ensemble refresh schedule.
- Held-out evaluation protocol.

Training transitions, probing transitions and computational time should be recorded separately.

Independent training repetitions should be prioritized when feasible, as the current comparison contains one trained ensemble per method.

## 9. Proposed two-week schedule

| Period | Experiment | Objective |
|---|---|---|
| Week 1 — Experiment 1 | Fixed epsilon-greedy | Investigate mixed scenario selection |
| Week 1 — Experiment 2 | Decaying epsilon | Investigate when uncertainty becomes useful |
| Week 2 — Experiment 3 | Alternative uncertainty measures | Investigate the reliability of scenario rankings |
| Week 2 — Experiment 4 | Diversity-aware selection or independent repetition | Investigate training coverage or validate earlier findings |

Each experiment includes implementation, training where necessary, evaluation and documentation.

The schedule is intentionally flexible. Depending on the findings, repeating a promising experiment with an independent training seed may be more valuable than introducing another selection strategy.

### Progress

- [x] Implement robotic-arm ball-catching environment.
- [x] Implement DQN ensembles.
- [x] Integrate probly uncertainty quantification.
- [x] Implement matched candidate and probing comparison.
- [x] Evaluate random and maximum uncertainty selection.
- [x] Analyze selection bias and trajectory diversity.
- [x] Investigate Q-value-scale sensitivity.
- [x] Publish reproducible experimental implementation.
- [ ] Experiment 1 — Fixed epsilon-greedy.
- [ ] Experiment 2 — Decaying epsilon-greedy.
- [ ] Experiment 3 — Alternative uncertainty measurements.
- [ ] Experiment 4 — Diversity-aware selection or independent repetition.
- [ ] Compare experimental results.
- [ ] Identify reusable functionality for probly.
- [ ] Prepare midterm presentation.

## 10. Potential contribution to probly

The robotic-arm environment is primarily a use case for investigating uncertainty-guided learning.

A potential software contribution would be a reusable scenario-selection interface that separates the following responsibilities:

```mermaid
flowchart TD
    A[Environment-specific candidate generation] --> B[Candidate probing]
    B --> C[Model predictions]
    C --> D[Probly uncertainty quantification]
    D --> E[Trajectory uncertainty aggregation]
    E --> F[Selection strategy]
    F --> G[Selected training scenario]
```

Possible reusable components include:

- Q-value uncertainty representations and adapters.
- Trajectory-level uncertainty aggregation.
- Epsilon-greedy scenario-selection strategies.
- Diversity-aware selection strategies.
- Configurable uncertainty scoring.
- Selection and computational-cost tracking.

The final scope should depend on experimental findings, existing functionality in probly and feedback from the group.

## 11. Open questions for group discussion

- Which of the proposed directions would be most relevant to probly?
- Should uncertainty primarily guide scenario selection, action selection or both?
- Which uncertainty representation is most appropriate for DQN ensembles?
- How can scenario diversity be incorporated without relying on environment-specific features?
- Can existing active-learning abstractions in probly be reused for sequential RL scenarios?
- Which components would justify a general-purpose library implementation rather than remaining experimental code?

The aim before the midterm is to establish a stable experimental foundation, investigate alternative uncertainty-guided strategies and identify a justified direction for the software contribution.
