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

So sieht das für Nutzerinnen und Nutzer aus (Stand 03.12. mit den echten Namen aus `probly_rl`, so auf
der Folie für den 21.12.):

```python
from probly_rl import UncertaintyDQN
from probly_rl.sb3 import WorldModelBonus

# Baustein 0: UncertaintyDQN nimmt "ensemble", "dropout" oder "subensemble";
# WorldModelBonus nutzt ein probly-Ensemble als Weltmodell
agent = UncertaintyDQN(env, uncertainty="ensemble", explore="switch")   # Baustein 1

env = WorldModelBonus(env, beta=0.05, fallback=regler)   # Baustein 2 (Bonus) und 3 (Fallback)
agent = PPO("MlpPolicy", env).learn(500_000)              # Algorithmus bleibt unverändert
```

**Wo der Branch `deepsea` steht (04.12.):** Baustein 1 ist als Blueprint `probly_rl` fertig, Baustein 0
hat drei Adapter. Deep Sea liefert die Belege, dass gezielte Exploration wirkt (30/30 gegen 6/30 auf
10×10). Seit 02.12. wird jede Änderung auf einer Testreihe aus sechs Umgebungen gemessen (`suite.py`).
Dort ist der neue Standard `ens_rainbow` (ε → UCB + Prior mit Dueling, Prioritized Replay,
Thompson + UCB und εz-greedy) gesichert besser als die bisherige Basis: IQM 0.66 gegen 0.55,
Differenz +0.11 [+0.06, +0.17] über 60 Seeds, und er schadet in keiner Umgebung (T36, T42, T53). Auch
auf den Seeds 20 bis 59, die bei der Auswahl der Bausteine nicht beteiligt waren, liegt er vorn.
**probly skaliert, DQN nicht:** Ab Deep Sea 20×20 löst DQN keinen Seed mehr, auch nicht mit fünffachem
Budget; Standard und Basis lösen 60 bis 93 % (T12, T48, T49, T51). **Den Gewinn
trägt die probly-Unsicherheit:** Dieselben Bausteine auf einem DQN ohne probly kommen nur auf
IQM 0.31 und lösen Deep Sea nicht (T34). Für die Bausteine 2 und 3 gibt es erste Fassungen für
stable-baselines3 (`probly_rl/sb3.py`, T33). Die Bausteine 2 und 3 aus dem Branch `simglucose`
sollten damit zusammengeführt werden (T7). Verlauf und nächste Schritte: [`BACKLOG.md`](BACKLOG.md).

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

*Stand 03.12.:* Zu Punkt 1: Den Bonus ins Lernziel des DQN zu legen hat geschadet (T22). Ein
Weltmodell-Bonus auf die Belohnung wirkt dagegen mit PPO (Deep Sea 10×10 in 9/10 statt 2/10, T33).
Der direkte Vergleich auf Deep Sea (T7): Bei DQN wirkt die Unsicherheit in der Aktionswahl viel stärker als im Bonus auf die Belohnung. Zu Punkt 3: β normalisieren hat für den DQN
nicht geholfen (T25), die ε-Phase bleibt der robuste Weg. Auf der Glukose-Simulation unterscheiden sich
die Einstellungen kaum (T36, T39).

## Ideen nach Bausteinen

Status: **erledigt** (gemessen, Ergebnis steht fest), **teilweise**, **geplant** (hat ein Todo) oder
**offen** (noch kein Todo). Stand 04.12.; Ergebnisse ausführlich in [`BACKLOG.md`](BACKLOG.md) und
[`docs/versuche/`](docs/versuche/README.md).

### Baustein 0: probly macht das Netz unsicher

| Idee | Status | Todo |
|---|---|---|
| I19 Subensemble mit mitlernendem Rumpf („3 Köpfe, ein Backbone“) | teilweise: eingebaut (`train_backbone`), auf Deep Sea 10×10 7/10 und 8/10 statt 10/10, nicht besser als das Ensemble | T3 |
| I40 Q und Q⁺ in getrennten Köpfen | offen | – |
| I20 Weitere Methoden: BatchEnsemble, Masksembles, Laplace, SNGP, DDU | teilweise: Ensemble, Dropout, Subensemble eingebaut | T17 |
| I21 Aleatorisch und epistemisch trennen (`het_net`, QR-DQN) | geplant | T13 |
| I22 Andere Dropout-Raten | offen | – |
| I17 Vielfalt im Ensemble fördern | offen | – |
| I23 Credal Sets und Kalibrierung von σ | offen | – |
| I36 Prior-Netze auch für das Glukose-Dynamikmodell | offen, mit Glukose abstimmen | – |

### Baustein 1: Unsicherheit in der Aktionswahl und Blick in die Zukunft (DQN)

| Idee | Status | Todo |
|---|---|---|
| I50 Neuer Standard `ens_rainbow` (D + P + T + εz) | **erledigt: +0.11 [+0.06, +0.17] gegen die Basis über 60 Seeds, schadet nirgends; ohne σ in der Priorität, Prioritized Replay bleibt nötig; auf Deep Sea trägt Dueling, auf MountainCar bleibt der Vorsprung auch mit doppeltem Budget** | T31, T36, T42, T43, T47, T52, T53 |
| I3 Braucht es den Wechsel ε → UCB mit Prior noch? | erledigt: der Prior trägt den Großteil, die ε-Phase hilft UCB beim Start (10×10: 30/30 gegen 26/30) | T4 |
| I13 Unsicherheit ins Target, damit der Agent in die Zukunft schaut | erledigt, negativ: großer Bonus schadet, kleiner ist neutral | T22 |
| I14 n-Schritt-Returns | erledigt, negativ: kein klarer Gewinn | T23 |
| I15 Adaptiv umschalten, β normalisieren | teilweise: β normalisieren negativ; kurze ε-Phase (10 %) schadet nirgends, knapp nicht gesichert besser; adaptiv umschalten offen | T15, T25 |
| I18 Replay nach Unsicherheit | erledigt: σ in der Priorität trägt nichts bei (+0.00 [−0.07, +0.08]) | T38, T41 |
| I41 Optimistisch handeln, pessimistisch lernen | erledigt, negativ: schadet auch schwach | T29, T32 |
| I42 εz-greedy | erledigt: Teil des neuen Standards, μ = 2 in der Kombination | T30, T37 |
| I43 Information-Directed Sampling | erledigt: robust gegen λ, auf Deep Sea schwächer als UCB, ohne ε-Phase schädlich | T29, T32 |
| I44 Rainbow-Bausteine | erledigt: Dueling auf Deep Sea 15×15 gesichert (29/30 gegen 22/30), Prioritized Replay trägt MountainCar (ohne: 10/20 statt 17/20 oben), NoisyNets helfen DQN nicht | T29 bis T35, T43 |
| I46 Thompson + UCB | erledigt: Teil des neuen Standards | T29, T30 |
| I49 εz-greedy mit μ je nach Umgebung | offen | – |
| I38 Weltmodell mit probly: Zukunft vorhersagen, vorausschauen | teilweise: als Bonus für PPO gebaut (`WorldModelBonus`); für den DQN und zum Vorausschauen geplant | T26, T27 |

### Baustein 2: Unsicherheit in der Belohnung

| Idee | Status | Todo |
|---|---|---|
| I45 PPO und SAC aus stable-baselines3 | erledigt: PPO + Weltmodell-Bonus löst Deep Sea 10×10 in 9/10 statt 2/10 (p < 0.01) | T29, T33 |
| I16 Explorations-Bonus, mit dem Wrapper aus `simglucose` abstimmen | teilweise: Bonus wirkt mit PPO, hilft DQN kaum (T7); Abstimmung mit dem Team offen | T7 |
| I35 Wo wirkt Unsicherheit besser: Aktionswahl oder Belohnung? | **erledigt: bei DQN in der Aktionswahl, 30/30 und 21/30 gegen 11/30 und 5/30 mit Bonus** | T7 |
| I37 Wrapper verallgemeinern: Schätzer für jede Umgebung, Fallback-Regler als Parameter | teilweise: `WorldModelBonus` hat Bonus und Fallback mit Regler als Parameter; Gauß-Ausgabe und Abstimmung mit dem Team offen | T7, T26 |
| I48 Weltmodell-Bonus für MountainCar | offen | – |

### Baustein 3: Sicherheit und stufenlose Aktionen

| Idee | Status | Todo |
|---|---|---|
| I27 Stufenlose Aktionen mit Ensemble-Critic | teilweise: Optimistic Actor-Critic (`OptimisticSAC`) erreicht auf MountainCarContinuous in 8/10 statt 0/10 das Ziel | T33 |
| I47 OAC mit vielen Critics, Minimum nur über zwei (REDQ) | offen | – |
| I28 Sicher erkunden, offline lernen (vor allem Glukose) | offen, Teile im Branch `simglucose` | – |

### Belege: Deep Sea und Testreihe

| Idee | Status | Todo |
|---|---|---|
| I39 Testreihe über mehrere Umgebungen statt nur Deep Sea | erledigt: `suite.py`, 6 Umgebungen, „schadet“ nur mit Mann-Whitney-Test; Glukose seit T44 nur für „schadet“, nicht im Gesamtwert | T24, T28, T44 |
| I1 Aussagekraft auf 15×15 (Power) | teilweise: ausgerechnet | T5 |
| I6 Ablationen | teilweise: Länge der ε-Phase, Ablation des neuen Standards; β, K, Prior-Stärke offen | T15, T34 |
| I8 Regret und IQM | teilweise: IQM und IQM-Differenz mit Bootstrap-Intervall in `suite.py`; Regret offen | T18 |
| I2 Größeres Budget auf 15×15 | geplant | T10 |
| I4 Mehrere Karten | geplant | T9 |
| I5 Skalierung bis 20×20 | **erledigt: probly skaliert bis 25×25, DQN ab 20×20 bei 0 (auch mit 500.000 Schritten); mit fester ε-Phase wachsen die Schritte bis zur Lösung etwa mit N²** | T12, T48, T49, T51 |
| I7 Gleiches Tuning für alle | teilweise: läuft über mehrere Nächte, 15 von 30 Versuchen; Zwischenstand: getunte Basis etwa so gut wie der Standard ungetunt (3 Seeds, verrauscht) | T16 |
| I9 σ mit dem echten Fehler vergleichen | geplant | T11 |
| I10 Andere Kodierung der Eingabe | offen | – |
| I11 Bandit-Test vorab | offen | – |
| I24 Weitere Baselines (Zählbonus, Tabelle, RND, …) | offen | – |

### Team und Vorstellung

| Idee | Status | Todo |
|---|---|---|
| I25 Blueprint für alle Teilprojekte ablegen | geplant | T2 |
| I26 Pseudocode und Endziel für den 21.12. | geplant | T1 |
| I29 LunarLander mit und ohne probly | teilweise: LunarLander ist Teil der Testreihe | T14 |
| I12 Agent zeigen (abspielen, interaktive Lernkurve) | offen | – |

### Beiträge an probly

| Idee | Status | Todo |
|---|---|---|
| I30 Issue: Varianzzerlegung ignoriert Gewichte | teilweise: Entwurf fertig | T6 |
| I31 Aktionswahl als probly-Decider | teilweise: Prototyp fertig, um IDS und Thompson + UCB erweitert | T8 |
| I32 Subensemble mit `freeze_backbone=False` | geplant | T20 |
| I33 Galerie-Beispiel | geplant | T19 |
| I34 Issue: `representer` ist langsam | offen | – |

## Auf einen Blick

| Baustein | Ideen | erledigt | teilweise | geplant | offen |
|---|---|---|---|---|---|
| 0 probly macht unsicher | 8 | 0 | 2 | 1 | 5 |
| 1 Aktionswahl und Zukunft | 13 | 10 | 2 | 0 | 1 |
| 2 Belohnung | 5 | 2 | 2 | 0 | 1 |
| 3 Sicherheit und stufenlose Aktionen | 3 | 0 | 1 | 0 | 2 |
| Belege: Deep Sea und Testreihe | 12 | 1 | 3 | 5 | 3 |
| Team und Vorstellung | 4 | 0 | 1 | 2 | 1 |
| Beiträge an probly | 5 | 0 | 2 | 2 | 1 |
| **gesamt** | **50** | **13** | **13** | **10** | **14** |
