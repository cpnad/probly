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

### Baustein 1: Unsicherheit in der Aktionswahl (DQN)

| Idee | Status | Todo |
|---|---|---|
| I3 Braucht es den Wechsel ε → UCB mit Prior noch? | geplant | T4 |
| I13 Unsicherheit ins Target, damit UCB weiter schaut | offen | – |
| I14 n-Schritt-Returns | offen | – |
| I15 Adaptiv umschalten, β normalisieren | offen | – |
| I18 Replay nach Unsicherheit gewichten | offen | – |

### Baustein 2: Unsicherheit in der Belohnung

| Idee | Status | Todo |
|---|---|---|
| I16 Explorations-Bonus, mit dem Wrapper aus `simglucose` abstimmen | geplant | T7 |
| I35 Wo wirkt Unsicherheit besser: Aktionswahl oder Belohnung? | geplant | T7 |

### Baustein 3: Sicherheit

| Idee | Status | Todo |
|---|---|---|
| I28 Sicher erkunden, offline lernen (vor allem Glukose) | offen, Teile im Branch `simglucose` | – |
| I27 Stufenlose Aktionen mit Ensemble-Critic (REDQ) | offen | – |

### Belege auf Deep Sea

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
| 0 probly macht unsicher | 6 | 3 | 3 |
| 1 Aktionswahl | 5 | 1 | 4 |
| 2 Belohnung | 2 | 2 | 0 |
| 3 Sicherheit | 2 | 0 | 2 |
| Belege auf Deep Sea | 11 | 8 | 3 |
| Team und Vorstellung | 4 | 3 | 1 |
| Beiträge an probly | 5 | 4 | 1 |
| **gesamt** | **35** | **21** | **14** |
