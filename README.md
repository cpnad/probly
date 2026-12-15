# glucose_sim_paul – RL-Glukoseregelung mit probly

Agenten (PPO, SAC, DQN, Ensemble-DQN) lernen in **simglucose**, Insulin für Typ-1-Diabetes zu dosieren.
**probly** liefert die Unsicherheit eines Dynamik-Ensembles. Sie steuert einen Neugier-Bonus im Training und einen
Sicherheits-Fallback auf den Basal-Bolus-Regler (BB). Die zentrale Frage: **Hilft probly den Agenten, auch ohne Fallback
und unter neuen Bedingungen, besser zu regeln?**

## Projektaufbau

| Pfad | Inhalt |
|---|---|
| `train.py` | einen Agenten trainieren (`--config`, `--timesteps`, `--set`) |
| `evaluate.py` | trainierten Agenten auf Testpatienten testen: `agent`, `agent+fallback`, `bb` |
| `compare.py` | mehrere Agenten × Seeds trainieren und vergleichen (`runs/compare/<tag>/report/`) |
| `overview.py` | **Gesamtübersicht**: wer nutzt was, Fallback-Anteil, hilft probly, TIR- und Lernkurven-Diagramme (`runs/overview/`) |
| `eval_shift.py` | Agenten unter neuen Bedingungen testen (größere Mahlzeiten, Sensorrauschen, …) |
| `eval_eth.py` | Agenten ohne neues Training im **ETH-Sportmodell** testen (Bedingungen E0–E4) |
| `glucose_rl/env.py` | Gym-Umgebung auf simglucose: 33 Eingaben, Aktion Basal + Bolus |
| `glucose_rl/uncertainty.py` | probly-Dynamik-Ensemble (sagt den nächsten CGM-Wert voraus) |
| `glucose_rl/wrappers.py` | Neugier-Bonus und Fallback (`influence.*` in den Configs) |
| `glucose_rl/ensemble_dqn.py` | Ensemble-DQN (5 Q-Köpfe, LCB-Vorsicht) |
| `glucose_rl/shift.py` | neue Testbedingungen S0–S4b für `eval_shift.py` |
| `glucose_rl/eth/` | zweiter Simulator: ETH T1D Exercise Model mit Sport (`simulator: eth`), Originalcode in `third_party/` |
| `glucose_rl/factory.py`, `callbacks.py`, `tb_logging.py` | Aufbau, Logging, TensorBoard |
| `configs/` | eine YAML pro Agent; `quick_transfer.yaml` für den SAC-Schnelltest |
| `tests/` | `python -m pytest tests -q` |
| `docs/PLAN_probly_transfer.md` | Plan: probly unter neuen Bedingungen und in anderen Simulatoren |
| `docs/ETH_T1D_Exercise_Integration.md` | Anleitung: Agenten im ETH T1D Exercise Model testen |
| `tools/build_deck.py` | erzeugt die PowerPoint aus den Ergebnissen (braucht `python-pptx`) |
| `tools/run_eval_eth.sh`, `tools/eth_report.py` | Sport-Test für alle Agenten starten und zusammenfassen (`runs/eth_sport/`) |
| `tools/reference_check.py` | Referenzlauf: prüft, dass Codeänderungen die bisherigen Ergebnisse nicht verändern |
| `runs/compare/1500k_2seeds/` | 5 Agenten × 2 Seeds × 1,5 Mio Schritte **mit** probly |
| `runs/compare/1500k_2seeds_ohne_probly/` | dieselben Agenten **ohne** probly (Bonus und Fallback im Training aus) |
| `runs/quick_transfer/` | SAC-Schnelltest A–D (40k Schritte), Ergebnisse in `ERGEBNIS.md` |
| `runs/overview/` | Ergebnis von `overview.py` |

## Wer verwendet was

| Agent | Aktionen | probly-Dynamik-Ensemble | eigenes Q-Ensemble |
|---|---|---|---|
| PPO kont. | stufenlos | Bonus + Fallback (Gruppe „mit probly“) | – |
| PPO diskr. | 7 × 5 Stufen | Bonus + Fallback | – |
| SAC kont. | stufenlos | Bonus + Fallback | – |
| DQN diskr. | 35 Stufen | Bonus + Fallback | – |
| Ens-DQN diskr. | 35 Stufen | Bonus + Fallback | ja, 5 Köpfe, vorsichtige Wahl im Test (LCB) |

- In der Gruppe „ohne probly“ sind Bonus und Fallback im **Training** aus. Das Dynamik-Ensemble wird trotzdem mittrainiert,
  damit man es im Test zuschalten kann.
- Ob und wie oft der Fallback eingreift, steht pro Lauf in `progress.csv` (`uncertainty/fallback_mean`) und in
  `eval/summary.csv` (`fallback_rate`). Zusammengefasst in `runs/overview/uebersicht.md`, Abschnitt 2.

# Befehle – Kurzanleitung

Alle Befehle im Terminal **im Projektordner** ausführen.

## 0. Jedes neue Terminal vorbereiten

```bash
cd <Projektordner>   # z. B. ~/PycharmProjects/glucose_sim_paul
source .venv/bin/activate
```

Aktiv ist die Umgebung, wenn vorne in der Zeile `(.venv)` steht.
Ohne diesen Schritt kommen Fehler wie `command not found` oder `No module named ...`.

---

## 1. Training starten

| Was | Befehl |
|---|---|
| Standard (SAC + Ensemble, 500.000 Schritte) | `python train.py` |
| Eigene Schrittzahl | `python train.py --timesteps 100000` |
| Mit MC-Dropout statt Ensemble | `python train.py --set uncertainty.method=dropout` |
| PPO + Dropout (fertige Konfiguration) | `python train.py --config configs/ppo_dropout.yaml` |
| Kurzer Test (ca. 1 Minute) | `python train.py --timesteps 5000 --set influence.warmup_steps=1000` |

**Kombiniert, z. B. 100.000 Schritte mit Dropout:**

```bash
python train.py --timesteps 100000 --set uncertainty.method=dropout run_name=sac_dropout
```

Regeln:
- `--timesteps` immer **vor** `--set` schreiben.
- Nach `--set` folgen beliebig viele Einstellungen `abschnitt.name=wert`, getrennt durch Leerzeichen.
- `run_name=...` bestimmt den Namen des Ergebnisordners. Sonst heißt er immer `sac_ensemble_…`,
  auch wenn du Dropout benutzt.

### Lange Trainings (Stunden)

```bash
caffeinate -i python train.py --timesteps 3000000 --set uncertainty.method=dropout run_name=sac_dropout_3M
```

`caffeinate -i` verhindert, dass der Mac einschläft. Das Netzteil sollte eingesteckt sein und das Terminal offen bleiben.

| Schritte | ≈ Dauer |
|---|---|
| 5.000 | 1 min |
| 100.000 | 20 min |
| 500.000 | 1,5–2 h |
| 3.000.000 | ca. 10 h |

### Training abbrechen

`Ctrl + C` im Terminal.
Achtung: Dann fehlen `agent.zip` und `uncertainty_model.pt`. Nur die Zwischenstände in
`checkpoints/` bleiben (alle 20 % der Schritte).

### Häufig geänderte Einstellungen (`--set`)

| Einstellung | Bedeutung | Beispiel |
|---|---|---|
| `uncertainty.method` | `ensemble` oder `dropout` | `uncertainty.method=dropout` |
| `agent.algo` | `SAC`, `PPO`, `DQN` oder `ENSDQN` | `agent.algo=PPO` |
| `influence.safety_fallback` | Fallback an/aus | `influence.safety_fallback=false` |
| `influence.exploration_bonus` | Explorations-Bonus an/aus | `influence.exploration_bonus=false` |
| `influence.bonus_beta` | Stärke des Bonus | `influence.bonus_beta=0.1` |
| `influence.fallback_quantile` | Wie oft der Fallback eingreift (0.95 ≈ 5 %) | `influence.fallback_quantile=0.9` |
| `env.patients` | Trainingspatienten | `'env.patients=["adult", "child"]'` |
| `tensorboard_details` | technische Kurven in TensorBoard | `tensorboard_details=false` |
| `run_name` | Name des Ergebnisordners | `run_name=mein_test` |

Listen wie bei `env.patients` in einfache Anführungszeichen `'...'` setzen.
Alle Einstellungen stehen in `configs/default.yaml`.

---

## 2. TensorBoard (Kurven ansehen)

In einem **zweiten Terminal**, damit das Training im ersten weiterläuft:

```bash
cd <Projektordner>   # z. B. ~/PycharmProjects/glucose_sim_paul
source .venv/bin/activate
tensorboard --logdir runs
```

Dann im Browser öffnen: **http://localhost:6006**. Beenden mit `Ctrl + C`.

Die Kurven aktualisieren sich während des Trainings automatisch, gelegentlich neu laden.
Nur einen bestimmten Lauf ansehen: `tensorboard --logdir runs/<ordnername>`

Die wichtigen Kurven:

| Gruppe | Worauf achten |
|---|---|
| **1 Blutzucker** | Zeit im Zielbereich ↑, Zeit unter 70/54 ↓ |
| **2 Training** | Episodenlänge → 480 (= ganzer Tag ohne Abbruch) |
| **3 Unsicherheit** | Epistemisch ↓, Vorhersagefehler ↓, Fallback-Anteil ca. 5 % |
| 9 Details | technisch, kann eingeklappt bleiben |

Tipp: Den Regler „Smoothing“ links auf etwa 0.8 stellen, dann sind die Kurven ruhiger.

---

## 3. Trainiertes Modell auswerten

```bash
python evaluate.py runs/<ordnername>
```

| Was | Befehl |
|---|---|
| Testpatienten, die im Training nie vorkamen (Standard) | `python evaluate.py runs/<ordner>` |
| Trainingspatienten | `python evaluate.py runs/<ordner> --split train` |
| Bestimmte Patienten | `python evaluate.py runs/<ordner> --patients adult child#003` |
| Mehrere Tage pro Patient | `python evaluate.py runs/<ordner> --episodes 3` |

Verglichen werden **agent** (allein), **agent+fallback** (mit Probly-Fallback) und **bb** (BBController).
Ergebnisse stehen in `runs/<ordner>/eval/`: `summary.csv` und ein Plot pro Patient (`.png`).

Ordnernamen herausfinden: `ls runs`

---

## 3b. Vergleich: kontinuierliche vs. diskrete Insulin-Aktionen

Der Agent kann das Insulin entweder **kontinuierlich** (beliebige Werte) oder **diskret**
(feste Stufen) wählen. Im diskreten Fall gibt es 7 Basal-Stufen (1/5, 1/2.9, 1/1.7, 1, 1.7, 2.9, 5-fach
der Patienten-Basalrate) und 5 Bolus-Stufen (0, 10, 20, 35, 50 g KH-Äquivalent) - also derselbe
Wertebereich, nur gerastert.

Verglichen werden 5 Agenten. Alle nutzen dasselbe probly-Dynamik-Ensemble (Fallback + Bonus):

| Variante | Agent | Aktionen | Config |
|---|---|---|---|
| `ppo_continuous` | PPO | kontinuierlich | `configs/ppo_continuous.yaml` |
| `ppo_discrete` | PPO | diskret, 7 × 5 | `configs/ppo_discrete.yaml` |
| `sac_continuous` | SAC | kontinuierlich | `configs/sac_continuous.yaml` |
| `dqn_discrete` | DQN | diskret, 35 Aktionen | `configs/dqn_discrete.yaml` |
| `ensdqn_discrete` | Ensemble-DQN (5 Q-Köpfe, nach probly-Fork) | diskret, 35 Aktionen | `configs/ensdqn_discrete.yaml` |

Verglichen werden die Paare **PPO kont. ↔ PPO diskr.** (nur der Aktionsraum ist anders),
**SAC ↔ DQN** und **SAC ↔ Ensemble-DQN** (typischer Algorithmus je Aktionsraum) sowie
**DQN ↔ Ensemble-DQN** (bringt das Q-Ensemble etwas?).

**Gleicher Start:** Bei kontinuierlichen Aktionen sorgt die Totzone (`bolus_deadzone`) dafür, dass
zufällige Aktionen am Anfang meist keinen Bolus geben. Ohne Angleichung wären bei den diskreten Stufen
4 von 5 Zufallsaktionen ein Bolus, die diskreten Agenten würden fast sofort unterzuckern. Darum nutzen
die diskreten Varianten `env.start_distribution`: Die Startverteilung der kontinuierlichen Variante wird
auf die Stufen gerundet - `gaussian` für PPO diskret (wie die Startpolicy von PPO kont., ~21 % Bolus),
`uniform` für DQN/Ensemble-DQN (wie die Zufallsaktionen von SAC, ~10 % Bolus). Gilt nur für den Start
bzw. die Zufallsaktionen; was die Agenten danach lernen, ist frei.

**Ensemble-DQN:** Idee aus `cpnad/probly` (`experiments/rl_uncertainty`): mehrere Q-Netze, ihre
Uneinigkeit ist die Unsicherheit (probly-Zerlegung). Bei der Auswertung wählt der Agent vorsichtig
`argmax(Q_mittel − β·Q_std)` mit β = `agent.eval_lcb_beta` (Standard 1.0). `evaluate.py` zeigt
zusätzlich den Modus `agent_mean` (β = 0), um den Effekt dieser Vorsicht zu sehen.

| Was | Befehl |
|---|---|
| Alles (5 Varianten × 3 Seeds, parallel, mit Auswertung) | `python compare.py train --seeds 0 1 2 --timesteps 500000 --tag v1` |
| Nur bestimmte Varianten | `python compare.py train --variants sac_continuous dqn_discrete ensdqn_discrete --seeds 0 1 2 --tag v1` |
| Kurzer Test (ca. 8 min) | `python compare.py train --seeds 0 1 --timesteps 8000 --eval-episodes 1 --set influence.warmup_steps=1000` |
| Bericht neu erzeugen | `python compare.py report runs/compare/<tag>` |
| Eine Variante einzeln trainieren | `python train.py --config configs/ensdqn_discrete.yaml` |
| Andere Stufen | `--set env.basal_levels=11 'env.bolus_levels_carbs=[0,5,10,20,30,50]'` |
| Vorsicht des Ensemble-DQN | `--set agent.eval_lcb_beta=2.0` |

Varianten können nachträglich in denselben `--tag` trainiert werden; der Bericht nimmt alle Läufe im Ordner.
Lange Läufe mit `caffeinate -i python compare.py train ...` starten. 15 Läufe à 500.000 Schritte
dauern mehrere Stunden; SAC ist am langsamsten.
Fortschritt: `tail -f runs/compare/<tag>/logs/*.log`.

**TensorBoard für alle Läufe zusammen:** `tensorboard --logdir runs/compare/<tag>`. Links mit dem
Filterfeld z. B. `sac|dqn` eingeben, um nur ein Paar zu sehen. Die Q-Ensemble-Unsicherheit des
Ensemble-DQN steht unter „3 Unsicherheit“.

Ergebnis in `runs/compare/<tag>/report/`:
- `report.md` - Zusammenfassung: Lerngeschwindigkeit, End-Leistung, Testergebnisse, p-Werte
- `learning_curves.png` - Lernkurven aller Varianten (kontinuierlich durchgezogen, diskret gestrichelt)
- `learning_curves_<a>_vs_<b>.png` - Lernkurven je Vergleichspaar
- `eval_boxplot.png` - TIR, Hypo, Hyper, mittlerer BZ auf den Testpatienten, inkl. BBController
- `training_summary.csv`, `eval_summary.csv`, `stats.csv` - Rohzahlen

Lesehilfe:
- **Hauptkennzahl ist `tir_full_day`**: Zeit im Zielbereich bezogen auf den ganzen Tag. Bricht eine
  Episode wegen Unter-/Überzucker ab, zählt die restliche Zeit als außerhalb. Die normale TIR
  (`tir_70_180`) bezieht sich nur auf die überlebte Zeit und lässt früh abbrechende Agenten zu gut aussehen.
- `steps` in der Testtabelle: überlebte Schritte (480 = ganzer Tag). Ist der Wert kleiner, brach die
  Episode wegen Unter-/Überzucker ab, und TIR & Co. gelten nur für diese kurze Zeit.
- `stats.csv`: `p_wilcoxon_paired` vergleicht zwei Varianten auf exakt denselben Testpatienten und
  Tagen (gepaart, aussagekräftiger); `p_welch_seeds` nimmt jeden Seed als einen Messpunkt (mit
  3 Seeds nur grob). p < 0.05 heißt: Der Unterschied ist wahrscheinlich kein Zufall.

---

## 3c. Sport-Test im ETH-Modell

Alles Bisherige läuft unverändert in simglucose. Das ETH-Modell wird nur benutzt, wenn man es ausdrücklich wählt:
in der Config `simulator: eth` (Standard und bei fehlendem Eintrag: `simglucose`) oder über `eval_eth.py`.

```bash
python eval_eth.py runs/quick_transfer/quick_C_stuetzraeder_20261214_103223 --episodes 2
zsh tools/run_eval_eth.sh                  # alle fertigen Agenten, danach runs/eth_sport/tabellen.md
zsh tools/run_eval_eth.sh ohne_probly      # 1500k ohne probly, sobald deren Training fertig ist
```

Bedingungen: E0 ohne Sport, E1 30 % VO2max 60 min, E2 60 % 60 min, E3 90 % 30 min, E4 wie E0 mit 10 min
Sensorverzögerung. Patienten: `eth_all` (Standardperson, T1D-V2, T1D-V3, Kinder 1–5).
Annahmen und Unterschiede zu simglucose: `docs/ETH_T1D_Exercise_Integration.md`, Abschnitt 0.

Referenzlauf nach Codeänderungen:

```bash
python tools/reference_check.py record runs/reference/nachher
python tools/reference_check.py compare runs/reference/vorher runs/reference/nachher
```

## 4. Was liegt in einem Ergebnisordner?

```
runs/<run_name>_<datum>_<uhrzeit>/
  config.yaml            verwendete Einstellungen
  agent.zip              trainierter Agent (erst am Ende des Trainings)
  uncertainty_model.pt   Probly-Modell (erst am Ende des Trainings)
  checkpoints/           Zwischenstände
  progress.csv           alle Trainingswerte
  uncertainty_log.csv    Unsicherheit + klinische Werte
  events.out.tfevents.*  Daten für TensorBoard
  eval/                  Ergebnisse von evaluate.py
```

---

## 5. Sonstiges

| Was | Befehl |
|---|---|
| Tests ausführen | `python -m pytest tests -q` |
| Hilfe zu den Optionen | `python train.py --help`, `python evaluate.py --help` |

### Übersicht „Hilft probly?“

```bash
python compare.py train --seeds 0 1 --timesteps 1500000 --tag 1500k_2seeds_ohne_probly \
    --set influence.exploration_bonus=false influence.safety_fallback=false   # Vergleichsgruppe ohne probly
python overview.py                                                            # -> runs/overview/uebersicht.md
```

### Fallback nur am Anfang („Stützräder“)

`influence.fallback_until_step=15000`: Fallback im Training nur bis zu diesem Schritt, danach regelt der Agent allein.
`null` (Standard) = Fallback immer. Im Test ist der Fallback davon unabhängig (Modus `agent+fallback`).

### Neue Bedingungen

```bash
python eval_shift.py runs/<ordner> --episodes 2       # S0 normal, S1 Mahlzeiten x1.5, S2 unangekündigt,
                                                       # S3 Sensorrauschen, S4a/b Insulinempfindlichkeit x1.3 / x0.7
```

Ergebnis in `runs/<ordner>/eval_shift/summary.csv`.

## 6. Häufige Fehler

| Meldung | Lösung |
|---|---|
| `command not found: tensorboard` / `No module named ...` | Schritt 0: `source .venv/bin/activate` |
| `Unbekannte Methode: 'dopout' … Meintest du 'dropout'?` | Tippfehler im Befehl, Vorschlag übernehmen |
| `unbekannter Schlüssel 'methd' - meintest du 'method'?` | Tippfehler bei `--set` |
| `UserWarning: pkg_resources is deprecated` | harmlose Warnung, ignorieren |
| `TensorFlow installation not found` | harmlose Meldung von TensorBoard, ignorieren |
| `FileNotFoundError … agent.zip` bei `evaluate.py` | Training wurde abgebrochen, der Lauf ist nicht fertig |
