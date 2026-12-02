# Übersicht: Endziel und alle Ideen nach Bausteinen

[`IDEEN.md`](IDEEN.md) sortiert die Ideen nach Thema, [`TODO.md`](TODO.md) die Aufgaben nach Termin.
Diese Datei ordnet alles danach, **zu welchem Baustein des Endziels es beiträgt**.

## Endziel (Vorschlag, am 21.12. im Team festlegen)

Nicht ein einzelner fertiger Lernalgorithmus, sondern ein **kleiner Baukasten**, mit dem man
probly-Unsicherheit in RL-Algorithmen einbaut, die man ohnehin nutzt: mit wenig Code und mit jeder
probly-Methode.

Im Team gibt es schon zwei verschiedene Wege:

| | Branch `deepsea` | Branch `simglucose` |
|---|---|---|
| RL-Algorithmus | eigener DQN | PPO und SAC aus stable-baselines3 |
| Aktionen | diskret | stufenlos |
| probly macht unsicher | das Q-Netz | ein Dynamikmodell (nächster Blutzucker) |
| Unsicherheit wirkt | in der Aktionswahl (UCB) | über einen Wrapper: Bonus auf die Belohnung, Sicherheits-Fallback |

Daraus ergeben sich ein gemeinsamer Unterbau und drei Andockstellen:

```mermaid
flowchart LR
    A["Netz<br/>(Q-Netz, Critic oder Dynamikmodell)"] --> B["Baustein 0<br/>probly macht es unsicher<br/>ensemble, dropout, subensemble, …"]
    B --> C["Baustein 1: Aktionswahl<br/>UCB, Thompson, LCB<br/>(DQN)"]
    B --> D["Baustein 2: Belohnung<br/>Explorations-Bonus<br/>(jeder Algorithmus)"]
    B --> E["Baustein 3: Sicherheit<br/>Fallback, vorsichtig handeln<br/>(jeder Algorithmus)"]
```

So könnte das für Nutzerinnen und Nutzer aussehen (Pseudocode):

```python
model = probly_rl.uncertain(net, method="ensemble")             # Baustein 0

agent = probly_rl.UncertaintyDQN(env, uncertainty="ensemble", explore="ucb")   # Baustein 1

env = probly_rl.ExplorationBonus(env, model, beta=0.1)           # Baustein 2
env = probly_rl.SafetyFallback(env, model, controller=regler)    # Baustein 3
agent = PPO("MlpPolicy", env).learn(500_000)                     # Algorithmus bleibt unverändert
```

**Wo der Branch `deepsea` steht:** Baustein 1 ist als Blueprint `probly_rl` fertig, Baustein 0 hat drei
Adapter. Deep Sea liefert die Belege, dass gezielte Exploration wirkt (30/30 gegen 6/30 auf 10×10).
Die Bausteine 2 und 3 kommen aus dem Branch `simglucose` und sollten zusammengeführt werden.

## Vergleich: Deep Sea und Glukose im Detail

Stand: Branch `simglucose` vom 01.12. (`glucose_rl/uncertainty.py`, `wrappers.py`, `callbacks.py`,
`configs/`). **Kurz: gleiche Idee, grundverschiedene Umsetzung.** Beide nutzen probly-Unsicherheit, um
gezielt zu erkunden, machen aber ein anderes Netz unsicher und setzen σ an einer anderen Stelle ein.

### Was gleich ist

| | Deep Sea | Glukose |
|---|---|---|
| probly-Methode | `ensemble` (`reset_params=True`), Dropout zum Vergleich | ebenso `ensemble` oder `dropout` |
| Unsicherheit | epistemisches σ aus `SecondOrderVarianceDecomposition` | ebenso |
| Mitglieder verschieden halten | Bootstrap-Masken, eigenes Target je Mitglied | eigener Minibatch je Mitglied |
| σ am Anfang nicht trauen | erst 30 % ε-greedy, dann UCB | `warmup_steps: 5000`, bevor der Bonus wirkt |
| Ergebnis | Ensemble klar besser als Dropout (30/30 gegen 8/30) | Ensemble besser als Dropout (Meeting) |

### Was grundverschieden ist

| | Deep Sea | Glukose |
|---|---|---|
| **probly macht unsicher** | das **Q-Netz**: Wie gut ist Aktion a? | ein **Dynamikmodell**: Wie ändert sich der Blutzucker nach (Zustand, Insulin)? |
| Ausgabe je Mitglied | ein Punktwert, also aleatorisch = 0 | **Mittelwert und Varianz**, also aleatorisch und epistemisch wirklich getrennt |
| **σ wirkt** | in der **Aktionswahl**: argmax(Q̄ + β·σ) | in der **Belohnung**: r + β·σ_epistemisch, normiert und begrenzt |
| Sicherheit | keine | **Fallback**: σ über dem 95-%-Quantil, dann übernimmt der Standardregler |
| RL-Algorithmus | eigener DQN, diskrete Aktionen | SAC oder PPO aus stable-baselines3, stufenlose Aktionen |
| Training des unsicheren Modells | zusammen mit RL (TD-Loss) | getrennt, überwacht (Gauß-NLL), alle 1.000 Schritte |
| Prior-Netze | ja, entscheidend (sonst fällt σ zusammen) | nein |
| probly-Aufruf | `TorchSample` direkt befüllt | `representer`, allgemein, aber langsamer |
| Forschungslinie | Bootstrapped DQN, UCB mit Q-Ensembles (Osband 2016, Chen 2017) | Exploration über Uneinigkeit von Dynamikmodellen (z. B. Pathak et al. 2019) |

### Was daraus folgt

1. **Der Vergleich Aktionswahl gegen Belohnung lohnt sich** (I35). Beim Bonus auf die Belohnung fließt σ
   über die Bellman-Updates in die Returns. Der Agent lernt dann, auch mehrere Schritte entfernte
   unsichere Bereiche anzusteuern. Genau das kann UCB nicht, es schaut nur einen Schritt weit (I13).
2. **Der Glukose-Wrapper ist so nicht wiederverwendbar** (I37). Er ruft glukose-eigene Funktionen auf
   (`planned_rate`, `bb_rate`, `insulin_feature`, `step_insulin`). Für die Bausteine 2 und 3 braucht es
   einen Schätzer, der für jede Umgebung aus (Zustand, Aktion) den nächsten Zustand vorhersagt, und den
   Fallback-Regler als Parameter. Das sind die „verallgemeinerten Funktionen“ aus dem Meeting.
3. **Voneinander lernen:**
   - Glukose von Deep Sea: Prior-Netze, weil σ ohne sie auf Deep Sea zusammenfiel (I36). LCB aus den
     Deciders als weichere Alternative zur harten Fallback-Schwelle.
   - Deep Sea von Glukose: den Bonus normieren und begrenzen (I15), die Aufwärmphase, und vor allem
     aleatorisch und epistemisch über Gauß-Ausgaben trennen (I21). Das ist dort schon umgesetzt.

## Ideen nach Bausteinen

Status: **erledigt**, **teilweise**, **geplant** (hat ein Todo) oder **offen** (noch kein Todo).

### Baustein 0: probly macht das Netz unsicher

| Idee | Status | Todo |
|---|---|---|
| I19 Subensemble mit mitlernendem Rumpf („3 Köpfe, ein Backbone“) | teilweise: eingefrorener Rumpf eingebaut | T3 |
| I20 Weitere Methoden: BatchEnsemble, Masksembles, Laplace, SNGP, DDU | teilweise: Ensemble, Dropout, Subensemble eingebaut | T17 |
| I21 Aleatorisch und epistemisch trennen (`het_net`, QR-DQN) | geplant | T13 |
| I22 Andere Dropout-Raten | offen | – |
| I17 Vielfalt im Ensemble fördern | offen | – |
| I23 Credal Sets und Kalibrierung von σ | offen | – |
| I36 Prior-Netze auch für das Glukose-Dynamikmodell | offen, mit Glukose abstimmen | – |

### Baustein 1: Unsicherheit in der Aktionswahl und Blick in die Zukunft (DQN)

| Idee | Status | Todo |
|---|---|---|
| I3 Braucht es den Wechsel ε → UCB mit Prior noch? | geplant | T4 |
| I13 Unsicherheit ins Target, damit der Agent in die Zukunft schaut | geplant | T22 |
| I14 n-Schritt-Returns | geplant | T23 |
| I15 Adaptiv umschalten, β normalisieren | geplant | T25 |
| I18 Replay nach Unsicherheit gewichten | offen | – |
| I38 Weltmodell mit probly: Zukunft vorhersagen, vorausschauen | geplant | T26, T27 |

### Baustein 2: Unsicherheit in der Belohnung

| Idee | Status | Todo |
|---|---|---|
| I16 Explorations-Bonus, mit dem Wrapper aus `simglucose` abstimmen | geplant | T7 |
| I35 Wo wirkt Unsicherheit besser: Aktionswahl oder Belohnung? | geplant | T7 |
| I37 Wrapper verallgemeinern: Schätzer für jede Umgebung, Fallback-Regler als Parameter | geplant | T7, T26 |

### Baustein 3: Sicherheit

| Idee | Status | Todo |
|---|---|---|
| I28 Sicher erkunden, offline lernen (vor allem Glukose) | offen, Teile im Branch `simglucose` | – |
| I27 Stufenlose Aktionen mit Ensemble-Critic (REDQ) | offen | – |

### Belege: Deep Sea und Testreihe

| Idee | Status | Todo |
|---|---|---|
| I1 Aussagekraft auf 15×15 (Power) | teilweise: ausgerechnet | T5 |
| I2 Größeres Budget auf 15×15 | geplant | T10 |
| I4 Mehrere Karten | geplant | T9 |
| I5 Skalierung bis 20×20 | geplant | T12 |
| I6 Ablationen | geplant | T15 |
| I7 Gleiches Tuning für alle | geplant | T16 |
| I8 Regret und IQM | geplant | T18 |
| I9 σ mit dem echten Fehler vergleichen | geplant | T11 |
| I10 Andere Kodierung der Eingabe | offen | – |
| I11 Bandit-Test vorab | offen | – |
| I24 Weitere Baselines (Zählbonus, Tabelle, RND, …) | offen | – |
| I39 Testreihe über mehrere Umgebungen statt nur Deep Sea | geplant | T24 |

### Team und Vorstellung

| Idee | Status | Todo |
|---|---|---|
| I25 Blueprint für alle Teilprojekte ablegen | geplant | T2 |
| I26 Pseudocode und Endziel für den 21.12. | geplant | T1 |
| I29 LunarLander mit und ohne probly | geplant | T14 |
| I12 Agent zeigen (abspielen, interaktive Lernkurve) | offen | – |

### Beiträge an probly

| Idee | Status | Todo |
|---|---|---|
| I30 Issue: Varianzzerlegung ignoriert Gewichte | Entwurf fertig | T6 |
| I31 Aktionswahl als probly-Decider | Prototyp fertig | T8 |
| I32 Subensemble mit `freeze_backbone=False` | geplant | T20 |
| I33 Galerie-Beispiel | geplant | T19 |
| I34 Issue: `representer` ist langsam | offen | – |

## Auf einen Blick

| Baustein | Ideen | davon geplant | offen |
|---|---|---|---|
| 0 probly macht unsicher | 7 | 3 | 4 |
| 1 Aktionswahl und Zukunft | 6 | 5 | 1 |
| 2 Belohnung | 3 | 3 | 0 |
| 3 Sicherheit | 2 | 0 | 2 |
| Belege: Deep Sea und Testreihe | 12 | 9 | 3 |
| Team und Vorstellung | 4 | 3 | 1 |
| Beiträge an probly | 5 | 4 | 1 |
| **gesamt** | **39** | **27** | **12** |
