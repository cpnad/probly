# Befehle – Kurzanleitung

Alle Befehle im Terminal **im Projektordner** ausführen.

## 0. Jedes neue Terminal vorbereiten

```bash
cd /Users/paul/Documents/VS_Code/Phyton/SEP_Glucose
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
| `agent.algo` | `SAC` oder `PPO` | `agent.algo=PPO` |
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
cd /Users/paul/Documents/VS_Code/Phyton/SEP_Glucose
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
| Alte Simulation mit BBController | `python run_sim.py` bzw. `python run_batch.py` |
| Hilfe zu den Optionen | `python train.py --help`, `python evaluate.py --help` |

## 6. Häufige Fehler

| Meldung | Lösung |
|---|---|
| `command not found: tensorboard` / `No module named ...` | Schritt 0: `source .venv/bin/activate` |
| `Unbekannte Methode: 'dopout' … Meintest du 'dropout'?` | Tippfehler im Befehl, Vorschlag übernehmen |
| `unbekannter Schlüssel 'methd' - meintest du 'method'?` | Tippfehler bei `--set` |
| `UserWarning: pkg_resources is deprecated` | harmlose Warnung, ignorieren |
| `TensorFlow installation not found` | harmlose Meldung von TensorBoard, ignorieren |
| `FileNotFoundError … agent.zip` bei `evaluate.py` | Training wurde abgebrochen, der Lauf ist nicht fertig |
