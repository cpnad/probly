# Entwurf: Issue und PR an probly (Aktions-Decider, T8)

Stand 03.12.: Der Code liegt im lokalen Branch `decider-action` (Commit `2300f11`, auf `origin/main`
von 1189b3a), noch nicht gepusht. Reihenfolge laut T8: erst das Issue, nach Rückmeldung der PR.

Was gegenüber dem Prototyp `deepsea_rl/probly_contrib/decider_action/` anders ist:

- Ablage in `src/probly/decider/action/` neben `categorical_distribution/`, Export aus `probly.decider`.
- NumPy wird direkt registriert, torch über `delayed_register(TORCH_VALUE)` erst beim ersten Aufruf
  mit einem `TorchSample` (wie bei den kategorialen Decidern).
- `NumpySample` statt des alten `ArraySample`, kein Import-Fallback für probly 0.9.1 mehr.
- Hilfsfunktionen mit Backend-Präfix (`_numpy_mean`, `_torch_sigma`, ...) für BKN001.
- Literatur als `:cite:` mit sechs neuen Einträgen in `docs/source/references.bib`.
- Tests nach Backend getrennt: `tests/probly/decider/action/` mit einer gemeinsamen Suite
  (`_suite.py`), `test_numpy.py`, `test_torch.py` und `test_common.py`. Dieselben Fälle wie im Prototyp.
- Eintrag in `CHANGELOG.md` unter „Development“.

Geprüft im Branch: `uv run prek run --all-files` grün, 58 Decider-Tests und die ganze Testsuite
(5472 bestanden, 10 übersprungen), Doctest im Modul. Die Sphinx-Dokumentation wurde nicht gebaut
(dauert mit allen Beispielen lange); die Bib-Einträge lassen sich mit pybtex lesen.

Offen vor dem Absenden:

- Mit den Betreuenden klären, ob der PR an diesen Fork (`cpnad/probly`) oder an das Original-Repo
  geht, und ob „Aktionen“ als Entscheidungsraum in `probly.decider` passt.
- JAX-Backend fehlt noch (`JaxSample` gibt es); als Folge-PR anbieten oder vorher ergänzen.
- Das Issue zu gewichteten Stichproben ([`issue_weighted_variance.md`](issue_weighted_variance.md))
  hängt damit zusammen: Solange die Varianzzerlegung Gewichte ignoriert, lehnen die Decider gewichtete
  Stichproben ab. Auf `main` am 03.12. geprüft: Der Fehler besteht noch (Varianz 25 statt 9).

Pushen und PR öffnen, wenn das geklärt ist:

```sh
git push -u origin decider-action
gh pr create --base main --head decider-action --title "Add action deciders for samples of action values" --body-file <PR-Text unten>
```

---

## Issue

**Title:** Deciders that turn a sample of action values into actions

**Description**

probly can represent the uncertainty of a value function, e.g. an ensemble of Q-networks gives a
`Sample` of Q-values with shape `(batch, actions)` per member. What is missing is the step from that
representation to a decision, the action an agent takes. `probly.decider` has this step for
categorical distributions (`categorical_from_mean`, `categorical_from_maximin`), but not for actions.

We propose `probly.decider.action` with six deciders, each a `flexdispatch` function with NumPy and
Torch backends:

| Decider | Rule |
|---|---|
| `action_from_mean` | greedy on the mean |
| `action_from_ucb` | argmax of mean + beta * sigma (optimism, exploration) |
| `action_from_lcb` | argmax of mean - beta * sigma (caution, safe deployment) |
| `action_from_thompson` | greedy on one member (Thompson sampling, Bootstrapped DQN) |
| `action_from_thompson_ucb` | one member plus a UCB bonus |
| `action_from_ids` | information-directed sampling (squared regret over information gain) |

sigma comes from `SecondOrderVarianceDecomposition`, with a choice of the epistemic or the total
component. Weighted samples are refused for now, because the decomposition ignores sample weights
(see the separate issue on weighted variance).

We use these deciders in a DQN with a probly ensemble on Deep Sea, MountainCar, Acrobot, CartPole,
LunarLander and a glucose control task. UCB and Thompson + UCB are part of our best setting.
We have an implementation with tests ready and would open a PR if this fits probly.

---

## PR

**Title:** Add action deciders for samples of action values

**Description**

Adds `probly.decider.action`, deciders that turn a sample of action values (e.g. Q-values from an
ensemble) into actions. Closes #<issue>.

- `action_from_mean`, `action_from_ucb`, `action_from_lcb`, `action_from_thompson`,
  `action_from_thompson_ucb`, `action_from_ids`, exported from `probly.decider`.
- NumPy registered eagerly, Torch lazily via `delayed_register(TORCH_VALUE)`, as for the categorical
  deciders.
- sigma from `SecondOrderVarianceDecomposition`; `uncertainty="epistemic"` (default) or `"total"`.
- Weighted samples raise `NotImplementedError`, since the variance decomposition ignores sample
  weights and mean and sigma would not fit together.
- Tests in `tests/probly/decider/action/`: a shared suite run for NumPy and Torch, plus
  backend-independent checks.
- References added to `docs/source/references.bib`; CHANGELOG entry.

Not included: a JAX backend (could follow in a separate PR).
