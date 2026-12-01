# SEP Glucose – RL mit probly-Unsicherheit

RL-Agenten (Stable-Baselines3) regeln die Insulinabgabe im Typ-1-Diabetes-Simulator
`simglucose`. Ein probly-Modell schätzt während des Trainings die Unsicherheit
und beeinflusst das Training.

## Aufbau

```
glucose_rl/
  env.py          Gymnasium-Env auf dem simglucose-Kern (Beobachtung, Aktion, Reward, Metriken)
  uncertainty.py  probly: Dynamikmodell (Ensemble oder MC-Dropout) -> aleatorisch/epistemisch
  wrappers.py     Unsicherheit -> Explorations-Bonus + Sicherheits-Fallback (BBController)
  callbacks.py    SB3-Callback: trainiert das probly-Modell online, loggt alles
  factory.py      baut alles aus der YAML-Konfiguration
configs/          default.yaml (SAC + Ensemble), ppo_dropout.yaml (PPO + MC-Dropout)
train.py          Training
evaluate.py       Agent vs. Agent+Fallback vs. BBController, mit Plots
tests/            Smoke-Tests (python -m pytest tests -q)
run_sim.py, run_batch.py   ursprüngliche Simulationen mit dem BBController
```

## Setup

- **Aktion**: Basalrate *und* Bolus (2-dimensional, `learn_bolus: true`). Der Bolus hat eine
  Totzone (`bolus_deadzone`), damit Zufallsaktionen zu Beginn nicht ständig Insulin geben.
- **Reward**: Zeit im Zielbereich (`tir`): +1 bei 70–180 mg/dL, −1 unter 70, −3 unter 54, −0.5 über 250.
- **Patienten**: Training auf den 10 Patienten aus `run_batch.py`, Test (`eval_patients`) auf
  6 anderen, die im Training nie vorkommen. Angaben wie `adult`, `all`, `adult#001-005`, `-child#003` sind möglich.
- **Beobachtung**: CGM-/Insulinverlauf, Insulin/Kohlenhydrate on Board, Tageszeit, Mahlzeit,
  Patientenparameter (CR, CF, TDI, Alter).

## So funktioniert die Unsicherheit

1. Ein Gauß-Netz sagt aus (Beobachtung, Insulinrate) die CGM-Änderung als `(mean, var)` voraus.
2. probly macht es unsicherheitsbewusst: `probly.method.ensemble` bzw. `probly.method.dropout`.
3. `probly.representer` + `SecondOrderVarianceDecomposition` (oder `decompose` für die Entropie-Zerlegung)
   liefern die **aleatorische** Unsicherheit (Rauschen) und die **epistemische** Unsicherheit (Modellwissen).
4. Die epistemische Unsicherheit wirkt so auf das Training:
   - **Explorations-Bonus**: `reward += beta * clip(epi / mittlere_epi, 0, bonus_clip)`
   - **Sicherheits-Fallback**: Ist `epi` über dem Quantil `fallback_quantile` (Standard 95 %),
     gibt der BBController das Insulin statt des Agenten.
   - **Monitoring**: TensorBoard (`uncertainty/*`, `clinical/*`) und `uncertainty_log.csv`.
5. Das Modell lernt online aus allen tatsächlich ausgeführten Übergängen weiter.

## Benutzung

```bash
source .venv/bin/activate
python train.py                                         # SAC + Ensemble
python train.py --config configs/ppo_dropout.yaml       # PPO + MC-Dropout
python train.py --set influence.bonus_beta=0.1 influence.safety_fallback=false
python train.py --set 'env.patients=["all", "-adult#002"]'
tensorboard --logdir runs
python evaluate.py runs/<run-ordner>                    # Testpatienten
python evaluate.py runs/<run-ordner> --split train      # Trainingspatienten
python evaluate.py runs/<run-ordner> --patients all --episodes 3
```

## Installation (neue Umgebung)

```bash
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PROBLY=0.0.0+cpnad
pip install -r requirements.txt
```
(Der Fork wird als ZIP installiert, weil `git` ohne akzeptierte Xcode-Lizenz nicht läuft:
`sudo xcodebuild -license`.)
