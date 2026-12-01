# Wissen und mögliche Fragen zum Projekt

Diese Datei sammelt alles, was man zum Projekt wissen sollte, um es vorzustellen und
Fragen zu beantworten. Die Idee selbst ist in [`UCB_Erklaerung.md`](UCB_Erklaerung.md)
ausführlich beschrieben.

Inhalt:
1. Das Projekt in drei Sätzen
2. Grundlagen, die man kennen sollte
3. Wie das Projekt genau aufgebaut ist
4. Ergebnisse und Zahlen zum Merken
5. Mögliche Fragen mit Antworten
6. Kritische Fragen und ehrliche Antworten
7. Begriffe

---

## 1. Das Projekt in drei Sätzen

1. Ein normaler DQN erkundet zufällig (ε-greedy) und findet deshalb in Umgebungen mit
   seltener Belohnung wie Deep Sea das Ziel kaum.
2. Wir trainieren stattdessen ein Ensemble aus fünf Q-Netzen mit probly und messen
   über ihre Uneinigkeit σ, wo der Agent noch wenig weiß.
3. Mit UCB (Q̄ + β·σ) erkundet der Agent gezielt diese Stellen. Mit Prior-Netzen löst die
   Variante „erst ε-greedy, dann UCB“ Deep Sea 10×10 in 30 von 30 Seeds und 15×15 in 22 von
   30, ein normaler DQN nur 6 und 1.

---

## 2. Grundlagen, die man kennen sollte

### Reinforcement Learning (RL)

Ein **Agent** handelt in einer **Umgebung**. In jedem Schritt sieht er einen **Zustand** s,
wählt eine **Aktion** a und bekommt eine **Belohnung** r und den nächsten Zustand s′. Ziel ist,
die Summe der zukünftigen Belohnungen zu maximieren, den **Return**. Spätere Belohnungen
werden mit dem **Diskontfaktor** γ (hier 0.99) abgewertet.

### Q-Werte und Q-Learning

Q(s, a) ist der erwartete Return, wenn man in s die Aktion a wählt und danach optimal
weiterspielt. Kennt man Q, wählt man einfach die Aktion mit dem größten Q-Wert.

Q-Learning lernt Q mit der **Bellman-Gleichung**:

```
Q(s, a)  ←  r + γ · max_a′ Q(s′, a′)
```

Der Wert eines Zustands ergibt sich also aus der Belohnung plus dem Wert des besten
Folgezustands.

### DQN (Deep Q-Network)

DQN (Mnih et al., 2015) lernt Q mit einem neuronalen Netz statt einer Tabelle. Drei Bausteine
machen das stabil:

| Baustein | Wozu |
|---|---|
| **Replay-Buffer** | speichert Erfahrungen (s, a, r, s′) und zieht zufällige Stapel daraus. Das bricht die Abhängigkeit zwischen aufeinanderfolgenden Schritten. |
| **Target-Netz** | eine eingefrorene Kopie des Netzes, die das Ziel r + γ·max Q(s′) berechnet. Wird nur alle paar hundert Schritte aktualisiert. Sonst jagt das Netz seinem eigenen, sich ständig ändernden Ziel hinterher. |
| **Exploration** | meist ε-greedy: mit Wahrscheinlichkeit ε eine zufällige Aktion, sonst die beste |

### Exploration gegen Exploitation

Der Agent muss abwägen: Nutzt er, was er schon weiß (**Exploitation**), oder probiert er
Neues, um vielleicht etwas Besseres zu finden (**Exploration**)? Zu wenig Exploration heißt,
er bleibt bei einer mittelmäßigen Lösung hängen. Zu viel heißt, er verschwendet Zeit.

### Warum ε-greedy oft nicht reicht

ε-greedy erkundet **ungerichtet**: Jeder Zufallsschritt ist unabhängig vom vorherigen, und
der Agent probiert auch längst bekannte Dinge erneut. Braucht man eine lange Kette richtiger
Entscheidungen, wird die Chance exponentiell klein. Was man dann braucht, heißt
**tiefe Exploration** (*deep exploration*): über viele Schritte konsequent in eine
unbekannte Richtung gehen.

### Zwei Arten von Unsicherheit

| | epistemisch | aleatorisch |
|---|---|---|
| Bedeutung | Unwissen des Modells | echter Zufall in der Welt |
| Beispiel | „Diesen Zustand habe ich noch nie gesehen.“ | „Der Würfel fällt jedes Mal anders.“ |
| Verschwindet mit mehr Daten? | ja | nein |
| Nützlich für Exploration? | **ja** | nein, man würde dem Rauschen hinterherlaufen |

### Ensembles

Mehrere Modelle mit gleichem Aufbau, die unabhängig lernen. Ihr Mittelwert ist eine gute
Schätzung, ihre Streuung ein Maß für epistemische Unsicherheit. Herkunft:

| Jahr | Idee | Von |
|---|---|---|
| 1996 | Bagging: Modelle auf zufälligen Teilen der Daten, dann mitteln | Breiman |
| 2016 | Bootstrapped DQN: Ensemble aus Q-Netzen für Exploration | Osband et al. |
| 2017 | Deep Ensembles: Unsicherheit neuronaler Netze messen | Lakshminarayanan et al. |
| 2018 | Randomized Prior Functions: Ensemble plus festes Zufallsnetz | Osband et al. |

### UCB (Upper Confidence Bound)

Aus der Banditen-Theorie (z. B. UCB1, Auer et al., 2002). Prinzip **„Optimismus bei
Unsicherheit“**: Man rechnet jeder Aktion den besten plausiblen Wert zu, also eine obere
Schranke. Unbekannte Aktionen sehen dadurch attraktiv aus und werden ausprobiert. Ist eine
Aktion bekannt, schrumpft die Schranke von selbst.

```
a = argmax_a [ Q̄(s, a) + β · σ(s, a) ]
```

### Thompson Sampling

Statt eines Bonus zieht man eine plausible Hypothese und handelt so, als wäre sie wahr. Beim
Ensemble: pro Episode ein Mitglied auslosen und ihm folgen. Das ist Bootstrapped DQN.

### Deep Sea

Test aus bsuite (Osband et al., 2020) für tiefe Exploration. N×N-Gitter, Start oben links,
jeder Schritt eine Zeile tiefer, Aktionen links oder rechts. Nur wer N-mal rechts geht,
bekommt unten rechts +1. Jeder Schritt nach rechts kostet 0.01/N. Optimaler Return: 0.99.
Welche Aktion „rechts“ ist, ist pro Feld zufällig festgelegt (`mapping_seed`).

Zufällig findet man das Ziel mit Wahrscheinlichkeit (1/2)^N:

| N | Chance pro Episode |
|---|---|
| 5 | 1/32 |
| 10 | 1/1.024 |
| 15 | 1/32.768 |
| 20 | ca. 1/1.000.000 |

### probly

Python-Bibliothek der LMU München (Hofman et al.) für Unsicherheit in maschinellem Lernen.
Sie macht aus normalen Modellen unsicherheitsbewusste Modelle (Ensembles, Dropout,
Bayes-Netze, Evidential, Credal Sets …) und misst ihre Unsicherheit. Im Projekt: Version
0.9.1 als Git-Submodule.

---

## 3. Wie das Projekt genau aufgebaut ist

### Was probly im Projekt macht und was eigener Code ist

| Schritt | wer | wo |
|---|---|---|
| 5 verschieden initialisierte Netze bauen | probly `ensemble(base, num_members=5, reset_params=True)` | `qensemble.py` |
| Vorhersagen als Stichprobe der Form (B, A, K) | probly `TorchSample` | `qensemble.py` |
| σ als epistemische Varianz | probly `SecondOrderVarianceDecomposition` | `qensemble.py` |
| Bootstrap-Masken, eigene Targets, Replay, Training | eigener torch-Code | `deepsea_agents.py`, `agents.py` |
| UCB-Regel, Umschalten, Thompson | eigener Code | `deepsea_agents.py`, `agents.py` |

**Formen:** probly liefert (B, A, K), also Batch, Aktionen, Mitglieder. Für das Training
nutzen wir (K, B, A).

**Aleatorisch = 0:** Die Netze geben pro Aktion nur einen Punktwert aus, keine Verteilung.
Deshalb ist der aleatorische Anteil der Zerlegung null, und die epistemische Varianz ist genau
die Varianz über die fünf Mitglieder.

### Warum die Mitglieder verschieden bleiben

1. **Startgewichte:** probly initialisiert jede Kopie neu.
2. **Bootstrap-Masken:** Jede Erfahrung bekommt eine Maske, z. B. `[1, 0, 1, 1, 0]`. Mitglied k
   lernt nur aus Erfahrungen mit Maske 1 (Wahrscheinlichkeit 0.5).
3. **Eigenes Target-Netz:** Mitglied k berechnet sein Ziel mit seinem eigenen Target-Netz.
   Mit einem gemeinsamen Ziel würden sich alle angleichen, und σ verschwände.

### Die vier Varianten im Proof of Concept

| Variante | Netze | Aktionswahl |
|---|---|---|
| DQN, ε-greedy | 1 | ε-greedy |
| Ensemble, ε-greedy | 5 | ε-greedy auf Q̄ |
| Ensemble, UCB | 5 | Q̄ + β·σ von Anfang an |
| Ensemble, ε → UCB | 5 | ε-greedy bis Episode 300, danach UCB |

### Einstellungen im Proof of Concept (`deepsea_agents.py`)

| Einstellung | Wert |
|---|---|
| Netz | 1 versteckte Schicht mit 64 Neuronen, ReLU |
| Mitglieder K | 5 |
| Bootstrap-Wahrscheinlichkeit | 0.5 |
| β | 2.0 |
| Umschalten | Episode 300 |
| ε | von 1.0 auf 0.1 über 300 Episoden |
| γ | 0.99 |
| Lernrate | 0.001 (Adam) |
| Batch | 64 |
| Replay-Buffer | 50.000 |
| Target-Update | alle 250 Schritte |
| Loss | MSE |
| Karte | `mapping_seed = 42` |
| Bewertung | alle 10 Episoden eine Episode ohne Zufall (argmax Q̄) |

Der neuere allgemeine Agent (`agents.py`) weicht davon ab: Huber-Loss, Double DQN,
Gradient Clipping, ε bis 0.05, Budget in Schritten statt Episoden. Mit ihm wurden die
Ergebnisse nachgerechnet (Abschnitt 4, „Nachgerechnet mit `agents.py`“). Er ist jetzt der
Hauptagent, `deepsea_agents.py` bleibt als ursprünglicher Versuch für die Heatmaps.

### Weitere Dateien

| Datei | Inhalt |
|---|---|
| `envs.py` | gleiche Schnittstelle für Deep Sea, Gymnasium (CartPole, MountainCar, Acrobot, LunarLander), JAXtari (Pong, Freeway, Breakout) und simglucose |
| `agents.py` | 8 Varianten inklusive Prior-Netze und Bootstrapped DQN |
| `benchmark.py` | Vergleich über Umgebungen, Seeds und Budgets |
| `compare.py` | Deep-Sea-Vergleich mit Lernkurven und Heatmaps |
| `tests/` | Unit-Tests, End-to-End-Tests (`pytest -m e2e`), Lerntests |

---

## 4. Ergebnisse und Zahlen zum Merken

### Nachgerechnet mit `agents.py` (die Zahlen zum Vorstellen)

Gleiches Budget für alle: 10×10 mit 10.000 Schritten (= 1.000 Episoden), 15×15 mit
30.000 Schritten (= 2.000 Episoden). 30 Seeds (0 bis 29), gelöst = Return ohne Zufall am
Ende über 0.5.

| Variante | 10×10 | 15×15 | Zeit pro Lauf (15×15) |
|---|---|---|---|
| DQN, ε-greedy | 6/30 | 1/30 | 18 s |
| Ensemble, ε-greedy | 21/30 | 5/30 | 70 s |
| Ensemble, UCB | 19/30 | 4/30 | 73 s |
| Ensemble, ε → UCB | 28/30 | 7/30 | 75 s |
| **Ensemble, ε → UCB + Prior** | **30/30** | **22/30** | 111 s |
| Bootstrapped DQN + Prior | 22/30 | 18/30 | 111 s |

Fisher-Test, zweiseitig, ε → UCB + Prior gegen …

| … | 10×10 | 15×15 |
|---|---|---|
| DQN | p < 10⁻¹⁰ | p < 10⁻⁷ |
| Ensemble, ε → UCB (ohne Prior) | p ≈ 0.49 | p ≈ 0.0002 |
| Bootstrapped DQN + Prior | **p ≈ 0.005** | p ≈ 0.41 (**nicht signifikant**) |

Fläche unter der Kurve „Anteil gelöst“ (Mittel über alle Messpunkte), 15×15: 0.40 gegen 0.32
für Bootstrapped DQN + Prior. Auf 10×10 0.64 gegen 0.34, Median des ersten gelösten Messpunkts
4.000 gegen 6.000 Schritte.

Was man daraus sagen kann:
- **Gegen DQN und alle Varianten ohne Prior klar besser**, auf beiden Größen.
- **Prior-Netze sind der entscheidende Baustein für 15×15** (7/30 → 22/30). Ohne Prior
  verschwindet σ zu früh, wie schon im Proof of Concept vermutet. Auf 10×10 braucht man
  den Prior kaum (28/30 → 30/30).
- **Gegen Bootstrapped DQN + Prior:** auf 10×10 signifikant besser und schneller. Auf 15×15
  vorn (73 % gegen 60 %), aber nicht signifikant. Dort steigt Bootstrapped DQN + Prior am Ende
  noch, mit mehr Budget könnte es aufholen. Ehrliche Aussage: „schneller, bei 10×10
  gesichert besser, bei 15×15 mindestens gleichauf“.
- Gewichtete Bellman-Updates (SUNRISE, Temperatur 10): unsere Variante 29/30 und 24/30,
  Bootstrapped DQN + Prior 26/30 und 20/30. Beide etwas besser oder gleich, am Abstand
  ändert sich nichts.
- Kosten: Das Ensemble mit Prior braucht etwa 6× die Rechenzeit von DQN, genauso viel wie
  Bootstrapped DQN + Prior.

Ergebnisse: `results/agents/`, Diagramm `results/agents/geloest.png`.

### Proof of Concept (`deepsea_agents.py`): Deep Sea 10×10, 1.000 Episoden, 10 Seeds

| Variante | gelöst | Ziel gefunden | erster Treffer (Median) |
|---|---|---|---|
| DQN, ε-greedy | 3/10 | 3/10 | Ep. 306 |
| Ensemble, ε-greedy | 5/10 | 5/10 | Ep. 262 |
| Ensemble, UCB | 5/10 | 6/10 | Ep. 664 |
| **Ensemble, ε → UCB** | **10/10** | **10/10** | Ep. 291 |

- „gelöst“ = Return 0.99 ohne Zufall am Ende
- Fisher-Test (von Hand gerechnet, zweiseitig): ε → UCB gegen DQN p ≈ 0.003,
  gegen Ensemble ε-greedy p ≈ 0.03
- „Ensemble, ε-greedy“ und „ε → UCB“ laufen bis Episode 300 mit gleichem Seed identisch.
  Die erste Variante findet das Ziel in 5 Seeds. Die übrigen 5 hat also die UCB-Phase
  selbst gefunden.

### Proof of Concept: Deep Sea 15×15, 2.000 Episoden, 10 Seeds

| Variante | gelöst |
|---|---|
| DQN, ε-greedy | 0/10 |
| Ensemble, ε-greedy | 0/10 |
| Ensemble, UCB | 0/10 |
| Ensemble, ε → UCB | 1/10 |

σ nach dem Training höchstens etwa 0.01. Hier stieß der Ansatz ohne Prior an seine Grenze.

### Geschwindigkeit

| Messung | Wert |
|---|---|
| probly `representer(...).predict()` | ca. 1,4 ms pro Aufruf |
| die 5 Netze selbst | ca. 0,03 ms |
| `TorchSample` direkt + probly-Zerlegung | ca. 0,17 ms (bitgleiche Werte) |
| Ensemble gegen einzelnes Netz, vorher | ca. 7× so langsam |
| Ensemble gegen einzelnes Netz, jetzt (nur Aktionswahl) | ca. 1,4× so langsam |
| ganzer Lauf inklusive Training, ohne Prior | ca. 4× so lange wie DQN |
| ganzer Lauf inklusive Training, mit Prior | ca. 6× so lange wie DQN |

Die 1,4× gelten nur für die Aktionswahl. Beim Training rechnet jedes Update alle 5 Netze
vorwärts und rückwärts (mit Prior zusätzlich 5 Prior-Netze vorwärts), deshalb dauert ein
ganzer Lauf 4- bis 6-mal so lange.

### Glukose-Simulation (erster Test)

`adolescent#001`, 20.000 Schritte (ca. 6 Wochen simuliert), 10 Seeds. Belohnung pro Schritt
1 − Risiko/100, pro Tag höchstens 480. Ein Tag bricht ab bei unter 70 oder über 350 mg/dl.

| Variante | Return am Ende | schlechtester Seed | abgebrochene Tage im Training | Zeit pro Lauf |
|---|---|---|---|---|
| DQN, ε-greedy | 435 ± 48 | 301 | 0 von 410 | 397 s |
| Bootstrapped DQN + Prior | 398 ± 70 | 249 | 12 von 414 | 493 s |
| Ensemble, ε → UCB + Prior | 440 ± 17 | 405 | 0 von 410 | 384 s |

- Im Mittel gleichauf mit DQN (Mann-Whitney p ≈ 0.34), kein Vorteil beim Ergebnis.
- Am stabilsten: kleinste Streuung, schlechtester Seed 405. Gegen Bootstrapped DQN + Prior
  ist die Streuung signifikant kleiner (Levene p ≈ 0.003), gegen DQN nicht (p ≈ 0.28).
- Nur Bootstrapped DQN + Prior hatte gefährliche Tage im Training. Thompson Sampling folgt
  einen ganzen Tag einem einzelnen Netz, auch einem falschen. UCB nutzt den Mittelwert.
- Rechenzeit gleich, weil die Simulation (4,7 ms pro Schritt) die meiste Zeit braucht.
- Einschränkungen: Kurven schon nach 4 Tagen flach, kaum Lernfortschritt sichtbar. Nur eine
  Person. Kein Vergleich mit der Standardtherapie in diesem Lauf.

**Mögliche Frage: „Warum hilft gezielte Exploration bei Glukose nicht mehr?“**
Weil es kein Erkundungsproblem wie Deep Sea ist. Der Agent bekommt bei jedem Schritt eine
Rückmeldung, nicht erst am Ende einer langen Kette. Der Nutzen der Unsicherheit liegt hier eher
bei Stabilität und Sicherheit als bei schnellerem Lernen.

### Noch nicht vorhanden

- Ergebnisse auf Gymnasium und JAXtari, bei simglucose längeres Budget und mehrere Personen
- Deep Sea 20×20 und größer, andere Karten (`mapping_seed`)
- größeres Budget auf 15×15, um zu sehen, ob Bootstrapped DQN + Prior aufholt

---

## 5. Mögliche Fragen mit Antworten

### Zur Idee

**Was ist der Kern des Projekts?**
Exploration nicht dem Zufall überlassen, sondern gezielt dorthin lenken, wo das Modell
unsicher ist. Die Unsicherheit kommt aus einem probly-Ensemble.

**Was genau ist σ?**
Die Standardabweichung der Q-Werte über die fünf Netze für einen Zustand und eine Aktion.
probly berechnet sie als Wurzel der epistemischen Varianz.

**Warum ist Uneinigkeit ein Maß für Unwissen?**
Wo viele Daten sind, lernen alle Netze dasselbe und stimmen überein. Wo keine Daten sind,
bleiben sie bei ihren unterschiedlichen Startwerten. Uneinigkeit zeigt also fehlende Daten.

**Was macht β?**
Es gewichtet die Neugier. β = 0 ist rein gierig, ein großes β erkundet viel. Im Projekt β = 2,
nicht systematisch getestet.

**Warum erst ε-greedy und dann UCB?**
Am Anfang kommt σ nur von den zufälligen Startgewichten und zeigt noch nicht, wo Wissen
fehlt. ε-greedy sammelt zuerst breit Daten. Danach ist σ nur noch auf wenig besuchten Wegen
groß, und UCB folgt diesen. Reines UCB ab dem Start war schwächer (mit 30 Seeds: 19/30
statt 28/30 auf 10×10).

**Ist das Ensemble ein Ersatz für DQN?**
Nein. Jedes Mitglied ist ein DQN mit normalem Update. Das Ensemble ändert nur das Modell
(5 Netze statt 1) und ermöglicht andere Arten der Aktionswahl.

**Was ist der Unterschied zwischen UCB und Thompson Sampling?**
UCB nimmt pro Schritt die optimistischste Schätzung (Q̄ + β·σ). Thompson zieht pro Episode
ein Mitglied und folgt ihm. Thompson erkundet über eine ganze Episode konsequent in eine
Richtung, UCB entscheidet jeden Schritt neu.

### Zu probly

**Warum probly und nicht einfach selbst 5 Netze bauen?**
Für ein Ensemble wäre das auch von Hand machbar. probly bringt aber eine einheitliche
Schnittstelle für viele Unsicherheitsmethoden und die Zerlegung in aleatorisch und
epistemisch. Damit lässt sich die Methode später austauschen (Dropout, Bayes-Netz, SNGP …),
ohne den Agenten umzuschreiben.

**Warum ist die aleatorische Unsicherheit null?**
Weil die Netze nur einen Wert pro Aktion ausgeben, keine Verteilung. Mit Köpfen, die auch eine
Varianz vorhersagen (`het_net`), wäre sie messbar.

**Warum wurde der `representer` umgangen?**
Er kostete etwa 1,4 ms pro Aufruf, die Netze selbst nur 0,03 ms. Wir rechnen die Netze direkt
und bauen daraus die probly-`TorchSample`. Die Werte sind bitgleich, die Ergebnisse
identisch, aber es ist etwa 8× schneller.

### Zu Deep Sea und den Ergebnissen

**Warum gerade Deep Sea?**
Weil es genau tiefe Exploration testet, sehr schnell läuft und sich die Schwierigkeit über N
genau einstellen lässt. Es ist ein anerkannter Test aus bsuite (DeepMind).

**Was heißt „gelöst“?**
Nach dem Training erreicht der Agent ohne Zufall den Return 0.99, geht also jedes Mal den
optimalen Weg.

**Warum 30 Seeds?**
RL-Ergebnisse schwanken stark zwischen Läufen. Ein einzelner Lauf sagt fast nichts aus. Der
Proof of Concept hatte 10 Seeds. Für den Vergleich mit Bootstrapped DQN + Prior reichte das
nicht, deshalb wurden es 30.

**Was zeigen die Heatmaps?**
Oben die Besuche je Feld während des Trainings, unten σ nach dem Training. Bei ε → UCB liegen
viele Besuche und hohes σ entlang der Diagonale, also auf dem Weg zum Ziel.

**Warum ist mapping_seed fest?**
Damit alle Varianten dieselbe Karte lösen und vergleichbar sind. Nachteil: Ergebnisse hängen
an dieser einen Karte.

### Zur Technik

**Was ist ein Seed?**
Der Startwert des Zufallsgenerators. Gleicher Seed ergibt bei uns exakt denselben Lauf, das
ist mit Tests geprüft.

**Wie lange dauert ein Lauf?**
Deep Sea 10×10 mit 1.000 Episoden: einige Sekunden für den DQN, beim Ensemble etwas länger.
Der ganze Vergleich mit 40 Läufen lief in etwa 6 Minuten (vor der Beschleunigung).

**Welche Umgebungen gibt es außer Deep Sea?**
CartPole, MountainCar, Acrobot, LunarLander (Gymnasium), Pong, Freeway, Breakout (JAXtari,
objektbasierte Atari-Beobachtungen) und eine Glukose-Simulation für Typ-1-Diabetes
(simglucose). Alle über `envs.py`, alle mit Smoke-Tests geprüft. Ergebnisse gibt es dort noch
keine.

**Wie ist die Glukose-Umgebung gebaut?**
Der Agent wählt alle 3 Minuten die Basalrate in 6 Stufen (0× bis 3× der Grundrate der Person).
Er sieht die Messwerte der letzten Stunde und die Tageszeit. Belohnung 1 − Risikoindex/100.
Ende unter 70 oder über 350 mg/dl oder nach 24 Stunden. Mahlzeiten sind zufällig, es gibt
keinen Mahlzeiten-Bolus.

---

## 6. Kritische Fragen und ehrliche Antworten

**„10 Seeds sind doch viel zu wenig.“**
Deshalb wurde auf 30 Seeds erweitert. Gegen DQN ist der Abstand riesig (15×15: 22/30 gegen
1/30). Gegen Bootstrapped DQN + Prior ist er auf 10×10 signifikant (30/30 gegen 22/30,
p ≈ 0.005), auf 15×15 nicht (22/30 gegen 18/30, p ≈ 0.41). Offen sind noch mehrere Karten. Für eine belastbare Aussage braucht es mehr Seeds und
mehrere Karten.

**„Das funktioniert doch nur bei 10×10.“**
Ohne Prior stimmt das: bei 15×15 nur 7 von 30 Seeds. Ursache: σ schrumpft auch in
unbekannten Zuständen zu schnell. Mit Prior-Netzen sind es 22 von 30. Größer als 15×15 wurde
noch nicht getestet.

**„Ist das nicht einfach Bootstrapped DQN?“**
Die Bausteine (Ensemble, Bootstrap-Masken, eigene Targets) sind dieselben. Anders ist die
Aktionswahl: UCB mit Umschalten statt Thompson Sampling. Im direkten Vergleich mit gleichem
Code, Budget und 30 Seeds: 30/30 gegen 22/30 auf 10×10 (p ≈ 0.005) und 22/30 gegen 18/30 auf
15×15 (nicht signifikant). Unser Verfahren findet das Ziel im Mittel früher.

**„Ensemble plus UCB gibt es doch schon.“**
Ja. Chen et al. (2017) haben Q-Ensembles mit UCB-Aktionswahl vorgeschlagen, SUNRISE
(Lee et al., 2021) kombiniert Bootstrap-Masken, UCB und gewichtete Bellman-Updates.
Das am besten selbst ansprechen. Neu sind hier: der Wechsel ε → UCB samt Erklärung, warum
reines UCB am Anfang scheitert; σ kommt aus probly, die Unsicherheitsquelle ist also
austauschbar; der direkte, sichtbare Vergleich auf Deep Sea (Besuchs- und σ-Karten).

**„Bootstrapped DQN + Prior löst Deep Sea doch schon viel größer.“**
Das stimmt für die Literatur. Bei gleichem Budget lag unser Verfahren bis 15×15 vorn (auf
15×15 nicht signifikant), größere Karten sind noch offen. Interessanter als
„besser als alles“ ist vielleicht: Welche Unsicherheitsmethode aus probly treibt Exploration
am besten, und was kostet sie?

**„Wurde fair verglichen?“**
Gemessen in Erfahrung ja: gleich viele Umgebungsschritte (10.000 bzw. 30.000), ein Update pro
Schritt, gleiche Seeds, gleiche Einstellungen, gleiche Bewertung. Unterschiede: Das Ensemble mit
Prior braucht etwa 6× so viel Rechenzeit wie DQN (111 s gegen 18 s auf 15×15), genauso viel wie
Bootstrapped DQN + Prior. Es hat 5× so viele trainierbare Parameter, jedes Mitglied sieht aber
nur etwa die Hälfte der Daten. Getuned wurde keine Variante.

**„Und bei gleicher Rechenzeit?“**
Getestet, 30 Seeds. DQN mit 6 Updates pro Schritt: 5/30 (10×10) und 1/30 (15×15), also
nicht besser. DQN mit 6× so vielen Schritten: 14/30 und 0/30. Unser Verfahren mit gleicher
Rechenzeit: 30/30 und 22/30 (gegen DQN mit 6× Schritten p ≈ 2·10⁻⁶ bzw. p < 10⁻⁹). Mehr
Rechenzeit ersetzt keine gezielte Exploration: Auf 15×15 findet zufälliges Ausprobieren den
Weg nur etwa einmal in 32.000 Episoden, 12.000 Episoden reichen da nicht. Ergebnisse:
`results/agents/gleiche_rechenzeit/`.

**„Was ist der Prior?“**
Ein festes, nie trainiertes Zufallsnetz pro Mitglied: Q_k = f_k + 3·p_k. Wo Daten sind, gleicht
f_k den Prior aus, und die Mitglieder werden sich einig. Wo keine Daten sind, bleiben die
verschiedenen Priors stehen, σ bleibt groß. Ohne Prior werden sich die Netze auch in nie
gesehenen Zuständen einig, σ verschwindet. Name aus der Bayes-Statistik (Annahme vor den
Daten), Methode: Randomized Prior Functions (Osband et al., 2018). Code: `WithPrior` in
`qensemble.py`.

**„Woher weiß man, dass es an der Unsicherheit liegt und nicht nur an mehr Parametern?“**
Ein Hinweis: „Ensemble, ε-greedy“ hat gleich viele Parameter wie „ε → UCB“, löst aber nur
21/30 statt 28/30 (10×10). Der Unterschied ist allein die Aktionswahl mit σ. Saubere Ablationen (ohne Masken,
gemeinsame Targets, anderes β) fehlen noch.

**„Warum β = 2 und Umschalten bei Episode 300?“**
Gesetzt, nicht getestet. Eine Variation beider Werte steht noch aus.

**„Misst σ wirklich Unwissen?“**
Bei 10×10 sieht man in der Heatmap, dass σ auf dem wenig besuchten Weg zum Ziel hoch ist.
Systematisch geprüft (σ gegen den echten Fehler |Q̄ − Q*|) ist es noch nicht.

**„Was ist mit verrauschten Umgebungen?“**
Noch nicht getestet. Ohne Trennung von aleatorischer und epistemischer Unsicherheit könnte
UCB dem Rauschen hinterherlaufen. Genau hier könnte probly mit `het_net` helfen.

**„Ist das für echte Anwendungen brauchbar?“**
Deep Sea ist ein Spielzeugproblem. Die Glukose-Simulation ist ein Schritt Richtung Anwendung,
aber stark vereinfacht und noch nicht ausgewertet. Für medizinische Anwendungen wäre eher die
umgekehrte Nutzung interessant: im Einsatz vorsichtig sein (Q̄ − β·σ) und bei großer
Unsicherheit an einen Standardregler abgeben.

**„Kann der Agent mehrere Umgebungen gleichzeitig lernen?“**
Nicht in der jetzigen Form. Jede Umgebung wird einzeln trainiert. Ohne Training zwischen sehr
verschiedenen Umgebungen wechseln geht grundsätzlich nicht, weil Beobachtungen und Aktionen
verschieden sind. Realistisch ist Übertragen innerhalb einer Familie (andere Person in der
Glukose-Simulation, verändertes Atari-Spiel). Dort könnte σ anzeigen, dass etwas neu ist.

---

## 7. Begriffe

| Begriff | Bedeutung |
|---|---|
| Agent | der Lernende, der Aktionen wählt |
| Umgebung | die Welt, in der er handelt |
| Episode | ein Durchlauf vom Start bis zum Ende |
| Return | Summe der (abgewerteten) Belohnungen einer Episode |
| γ (gamma) | Diskontfaktor, wie stark spätere Belohnungen zählen |
| Q(s, a) | erwarteter Return für Aktion a in Zustand s |
| Bellman-Update | Q(s, a) ← r + γ·max Q(s′, ·) |
| Replay-Buffer | Speicher vergangener Erfahrungen |
| Target-Netz | eingefrorene Kopie des Netzes für stabile Ziele |
| ε-greedy | mit Wahrscheinlichkeit ε zufällig, sonst beste Aktion |
| Ensemble | mehrere Netze mit gleichem Aufbau, die unabhängig lernen |
| K | Anzahl der Mitglieder (hier 5) |
| Q̄ | Mittelwert der Q-Werte über die Mitglieder |
| σ | Standardabweichung über die Mitglieder, epistemische Unsicherheit |
| Bootstrap-Maske | legt fest, welches Mitglied aus welcher Erfahrung lernt |
| UCB | Aktionswahl nach Q̄ + β·σ, „Optimismus bei Unsicherheit“ |
| LCB | Aktionswahl nach Q̄ − β·σ, vorsichtig |
| Thompson Sampling | pro Episode einer zufälligen Hypothese folgen |
| Prior-Netz | festes Zufallsnetz pro Mitglied, hält σ in unbekannten Zuständen groß |
| epistemisch | Unwissen, sinkt mit Daten |
| aleatorisch | echter Zufall, bleibt |
| tiefe Exploration | über viele Schritte gezielt in Unbekanntes gehen |
| Seed | Startwert des Zufalls, macht Läufe wiederholbar |
| Ablation | einen Baustein weglassen, um seinen Beitrag zu messen |
| Fisher-Test | Test, ob zwei Erfolgsquoten sich signifikant unterscheiden |
| bsuite | Testsammlung von DeepMind, darin Deep Sea |
| probly | Bibliothek für Unsicherheit in ML, hier für Ensemble und σ |
| JAXtari | Atari-Spiele in JAX mit objektbasierten Beobachtungen |
| simglucose | Simulator für Typ-1-Diabetes (UVA/Padova) |

---

## Wichtige Quellen

- Mnih et al. (2015): *Human-level control through deep reinforcement learning*. DQN.
- Osband et al. (2016): *Deep Exploration via Bootstrapped DQN*.
- Lakshminarayanan et al. (2017): *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*.
- Osband et al. (2018): *Randomized Prior Functions for Deep Reinforcement Learning*.
- Osband et al. (2020): *Behaviour Suite for Reinforcement Learning* (bsuite, Deep Sea).
- Auer et al. (2002): *Finite-time Analysis of the Multiarmed Bandit Problem* (UCB1).
- O’Donoghue et al. (2018): *The Uncertainty Bellman Equation and Exploration*.
- Chen et al. (2017): *UCB Exploration via Q-Ensembles*.
- Lee et al. (2021): *SUNRISE: A Simple Unified Framework for Ensemble Learning in Deep RL*.
- Nikolov et al. (2019): *Information-Directed Exploration for Deep Reinforcement Learning*.
- probly: https://github.com/pwhofman/probly
