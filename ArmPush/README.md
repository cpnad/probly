# ArmPush: Roboterarm schiebt einen Würfel (spärliche Belohnung) + Exploration mit probly-Unsicherheit

Ein Franka-Panda-Roboterarm lernt in PyBullet, einen Würfel in einen Zielbereich zu schieben. In jeder Episode sind Position und Ausrichtung des Würfels, die Zielrichtung und die Startposition des Arms zufällig.
Nur wenn der Mittelpunkt des Würfels den Zielbereich (Radius 4 cm) erreicht, gibt es die Belohnung 1, sonst immer 0; es gibt keine Hilfspunkte.
Der Arm folgt keinem fest programmierten Skript: In jedem Schritt wählt das RL, in welche der 8 horizontalen Richtungen sich die Fingerspitze um 2,5 cm bewegt, höchstens 50 Schritte pro Episode.

Forschungsfrage: Lernt der Arm bei einer Aufgabe mit spärlicher Belohnung, bei der Exploration schwierig ist, schneller und stabiler, wenn er die Unsicherheit eines probly-Ensembles zur Exploration nutzt?

## Dateien

| Datei | Zweck |
|---|---|
| `arm_push_env.py` | PyBullet-Umgebung (gleiche Schnittstelle wie SlideStop: `reset(seed)`, `step(action)`), drei Schwierigkeitsstufen, dazu ein handgeschriebenes Schiebeskript, das prüft, ob die Aufgabe lösbar ist |
| `agents.py` | DQN und probly-Ensemble-Agenten (4 Varianten, siehe unten) |
| `train.py` | Training; während des Trainings regelmäßige greedy-Auswertung auf festen Testanordnungen, parallelisierbar |
| `analyze.py` | Zusammenfassung: Lernkurven, AUC, finale Erfolgsrate, Schritte bis zum Schwellenwert, gepaarte Tests |
| `watch.py` | Öffnet ein PyBullet-Fenster, um ein trainiertes Modell, das handgeschriebene Skript oder eine Zufallsstrategie anzusehen |
| `test_env.py` | Schneller Selbsttest von Umgebung und Agenten |

## Verglichene Methoden

| Variante | Netze | Exploration | Rolle |
|---|---|---|---|
| `dqn` | 1 | ε-greedy | Baseline |
| `ens_eps` | 5 (probly-Ensemble) | ε-greedy (nach mittlerem Q) | Kontrollgruppe: gleiche Netze und gleiche probly-Methode, aber ohne Unsicherheit |
| `ens_ts` | 5 | pro Episode ein zufälliges Mitglied ziehen und die ganze Episode danach handeln | **probly-Hauptmethode** (Bootstrapped DQN / Thompson-artige tiefe Exploration) |
| `ens_ucb` | 5 | `mean + beta * sigma`, sigma ist die epistemische Unsicherheit aus probly | zweite probly-Methode |

Alle Methoden handeln in den ersten 5000 Schritten zufällig (gleicher Start), danach explorieren sie nach ihrer jeweiligen Regel. Bei der Auswertung ist die Exploration immer aus; gewählt wird greedy nach dem mittleren Q.
**Ob die Unsicherheit etwas bringt, zeigt vor allem der Vergleich von `ens_ts` / `ens_ucb` mit `ens_eps`**; beim Vergleich mit `dqn` mischt sich der Effekt der „5 Netze“ selbst mit hinein.

## Schwierigkeit

| Stufe | Abstand Würfel – Ziel |
|---|---:|
| easy | 10 cm |
| medium | 17 cm |
| hard | 24 cm |

Erwartung: Je schwieriger, desto seltener findet zufällige Exploration einen Erfolg, desto schwerer tut sich DQN, und desto deutlicher sollte der Vorteil von probly sein.

## Installation

Benötigt Python 3.10 oder neuer (SlideStop nutzt 3.12). Terminal in diesem Ordner öffnen:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; unter macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python test_env.py              # Selbsttest, ca. 1 Minute
python watch.py --scripted      # zeigt, wie das handgeschriebene Skript schiebt (öffnet ein Fenster)
```

## Empfohlener Ablauf der Experimente

**Schritt 1: Schwierigkeit prüfen (nur DQN)**

```bash
python train.py --variants dqn --difficulties easy medium hard --seeds 7 17 27 --steps 150000 --workers 3
python analyze.py
```

Gewünschtes Bild: Auf easy lernt DQN die Aufgabe, auf hard tut es sich deutlich schwer, hat aber nicht gar keine Erfolge.
Ist hard auch für DQN leicht, den Abstand vergrößern (`DIFFICULTIES` in `arm_push_env.py`);
lernt DQN selbst auf easy gar nichts, `--steps` erhöhen oder den Abstand verkleinern.

**Schritt 2: Kleiner Vergleich**

```bash
python train.py --variants dqn ens_eps ens_ts ens_ucb --difficulties medium --seeds 7 17 27 --workers 4
python analyze.py
```

**Vergleich über 1 Million Schritte nach der Korrektur (derzeit empfohlen)**

```bash
python train.py --variants dqn ens_eps ens_ts --difficulties medium hard --seeds 7 17 27 ^
    --steps 1000000 --eval-interval 25000 --buffer 500000 --workers 3 --output results_1m_fixed
python analyze.py --results results_1m_fixed
```

**Schritt 3: Hauptexperiment (10 Seeds, Hauptkennzahl vorab festgelegt: AUC)**

```bash
python train.py --variants dqn ens_eps ens_ts ens_ucb --difficulties easy medium hard ^
    --seeds 7 17 27 37 47 57 67 77 87 97 --steps 150000 --workers 4
python analyze.py
```

(Im Windows-Terminal mit `^` umbrechen, unter macOS/Linux mit `\`.) Fertige Läufe werden automatisch übersprungen; nach einer Unterbrechung einfach denselben Befehl erneut ausführen.

## Ausgaben und Kennzahlen

Jeder Lauf schreibt nach `results/<Stufe>/<Methode>_seed<Seed>/`:

- `eval_curve.csv`: greedy-Erfolgsrate auf 30 festen Testanordnungen, alle 10.000 Schritte
- `training.csv`: pro Trainingsepisode Erfolg ja/nein, Anteil der Aktionen abweichend von greedy, mittleres sigma
- `config.json`, `model.pt`

Von `analyze.py` berechnete Kennzahlen:

| Kennzahl | Bedeutung |
|---|---|
| **AUC (Hauptkennzahl)** | Fläche unter der Lernkurve, also der Mittelwert der Erfolgsraten über alle Auswertungspunkte. Belohnt gutes und frühes Lernen |
| Finale Erfolgsrate | Erfolgsrate bei der letzten Auswertung |
| Seeds über dem Schwellenwert | Wie viele Seeds mindestens einmal 50 % erreicht haben (Stabilität) |
| Schritte bis zum Schwellenwert | Wie schnell gelernt wird; Seeds, die ihn nie erreichen, zählen mit der Gesamtschrittzahl |

Dazu gepaarter t-Test und Wilcoxon-Test über gleiche Seeds, ausgegeben in `results/summary.md`; die Lernkurven liegen in `results/learning_curves_<Stufe>.png`.

## Rechenaufwand

Auf einem CPU-Kern brauchen 10.000 Schritte etwa 45 Sekunden für DQN und etwa 90 Sekunden für ein Ensemble, je nach Rechner.
Ein Lauf mit 150.000 Schritten: DQN ca. 11 Minuten, Ensemble ca. 23 Minuten.
Schritt 3 komplett (4 Methoden × 3 Stufen × 10 Seeds = 120 Läufe) dauert auf einem Kern ca. 40 Stunden; mit `--workers` passend zur Zahl der CPU-Kerne deutlich weniger.

## Trainingsstabilität (Korrektur vom 2026-12-15)

Im ersten Experiment über 1 Million Schritte (`results_1m`) lernten beide Ensemble-Methoden anfangs schneller als DQN, brachen danach aber alle auf 0 ein.
Ursache ist **divergierende Q-Werte**: Die echten Q-Werte dieser Aufgabe liegen immer in [0, 1], in den abgestürzten Modellen erreichten sie jedoch 2 bis 14,
und Loss und sigma stiegen gleichzeitig stark an. Jedes Ensemble-Mitglied lernt überwiegend aus Daten, die „andere“ Mitglieder gesammelt haben (off-policy);
die Aktionen, die es selbst überschätzt, werden selten wirklich ausgeführt und deshalb nicht korrigiert. Darum divergieren Ensembles leichter als DQN (DQN brach auch einmal ein).

Jetzt sind standardmäßig zwei Stabilisierungen aktiv, für alle Methoden gleich:

| Einstellung | Wirkung | Parameter |
|---|---|---|
| TD-Ziel auf [0, 1] begrenzen | Überschätzung höchstens bis 1; unterbricht den Kreislauf „Überschätzung → höheres Ziel → noch mehr Überschätzung“ | standardmäßig an; `--no-target-clip` schaltet ab |
| Soft-Update des Zielnetzes | Bei jedem Gradientenschritt bewegt sich das Zielnetz nur um `tau` zum neuen Wert, statt alle 1000 Schritte schlagartig ersetzt zu werden | `--tau 0.005` (Standard); `--tau 0` stellt das alte harte Update wieder her |

Zur Überwachung werden während des Trainings Q-Werte protokolliert:

- Das Terminal gibt bei jeder Auswertung `q_max` aus; über 1,5 erscheint eine `WARNING`, ein Hinweis auf beginnende Divergenz.
- `eval_curve.csv` hat neu `q_mean` und `q_max` (mittlerer und größter Q-Wert auf Replay-Daten).
- `training.csv` hat neu `max_q` (größter Q-Wert der gewählten Aktion innerhalb der Episode).

Mit `--no-target-clip --tau 0` lässt sich die Einstellung vor der Korrektur nachstellen. Ergebnisse vor und nach der Korrektur bitte in getrennten Ausgabeordnern ablegen und nicht miteinander vermischen.

## Einschränkungen

- 5 Netze kosten etwa 5-mal so viel Rechenzeit wie 1 Netz; gleich viele Umgebungsschritte bedeuten nicht gleich viel Rechenaufwand.
- `ens_ts` und `ens_ucb` verwenden nach der Aufwärmphase keine ε-Zufallsaktionen mehr; der Unterschied zu `ens_eps` umfasst also beides: „mit oder ohne Unsicherheit“ und „mit oder ohne ε-Zufall“.
- Der Arm bewegt sich nur in der horizontalen Ebene, die Finger bleiben geschlossen, die Höhe ist fest; eine übliche Vereinfachung für Schiebeaufgaben.
- `training.csv` enthält Explorationsaktionen; ob gelernt wurde, zeigt `eval_curve.csv` (greedy).
