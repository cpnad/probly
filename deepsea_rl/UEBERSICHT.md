# Übersicht: Endziel und alle Ideen nach Bausteinen

[`IDEEN.md`](IDEEN.md) sortiert die Ideen nach Thema, [`TODO.md`](TODO.md) die Aufgaben nach Termin.
Diese Datei ordnet alles danach, **zu welchem Baustein des Endziels es beiträgt**.

## Endziel (Vorschlag, am 21.12. im Team festlegen)

Nicht ein einzelner fertiger Lernalgorithmus, sondern ein **kleiner Baukasten**, mit dem man
probly-Unsicherheit in RL-Algorithmen einbaut, die man ohnehin nutzt: mit wenig Code und mit jeder
probly-Methode.

Im Team gibt es sechs Branches mit RL (Stand 07.12.):

| Branch | RL-Algorithmus | Aktionen | Was unsicher wird | Unsicherheit wirkt | Ergebnis mit Unsicherheit |
|---|---|---|---|---|---|
| `deepsea` | eigener DQN (dazu PPO, SAC) | diskret | Q-Netz (probly) | Aktionswahl (ε → UCB) | gesichert besser gegen dasselbe ohne probly; LunarLander schlechter |
| `simglucose` | SAC, PPO (stable-baselines3) | stufenlos | Dynamikmodell (probly) | Bonus auf die Belohnung, Fallback | besser, 1 Seed: Zeit im Zielbereich 90.7 % statt 81 bis 82.5 % |
| `RobotArm_SlideStop` | eigener DQN | 45 Schüsse | Q-Netz (probly) | Aktionswahl (ε → UCB) | gemischt, 3 Seeds |
| `robotic-arm-ball-catching` | eigener DQN | 7 | 3 DQNs (probly) | Auswahl der Trainingsszenarien | schlechter: 73.7 % statt 80.7 % gefangen |
| `atari-uncertainty-agent` | eigener Agent im Stil von PQN, JAX/Flax | 18, aus Pixeln | 8 Köpfe mit Prior-Netzen, **ohne probly** | Neugier-Belohnung | 4 Spiele über Menschen-Niveau; kein Vergleich ohne Unsicherheit |
| `feature/lunarlander-risk-aware-exploration` | eigener DQN | 4 | 3 DQNs (probly) | ε-Zweig: unsicherste Aktion | schlechter: Return 0.5 statt 129, Lander schwebt |

Die anderen Branches sind unten unter [Vergleich mit den Roboter-Branches](#vergleich-mit-den-roboter-branches) und
[Neue Branches und Ergebnisse (Stand 07.12.)](#neue-branches-und-ergebnisse-stand-0712) beschrieben, als Seite für
das Team in [`docs/seite/branches_vergleich.html`](docs/seite/branches_vergleich.html)
([online](https://claude.ai/artifact/Xv1ATqqgEm8horEHkxTLqe)).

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
Budget; Standard und Basis lösen 60 bis 93 % (T12, T48, T49, T51). **Gleiches
Tuning ändert nichts (T16):** Keine getunte Einstellung ist auf 40 Seeds gesichert besser als ihre
Voreinstellung, Standard − DQN bleibt +0.47. **Gegen starke Verfahren ohne probly (T54):** Mit denselben,
extern abgestimmten Einstellungen (rl-baselines3-zoo) ist der Standard besser als DQN ohne probly, gesichert
mit dem Budget, für das die Einstellungen gemacht sind (+0.10 [+0.06, +0.16]), knapp nicht gesichert mit dem
kurzen Budget (+0.10 [−0.02, +0.21], 40 Seeds). Besser auf MountainCar, Acrobot und CartPole, schlechter auf
LunarLander. Die Basis allein bringt auf diesen Einstellungen nichts; ihr früherer Vorsprung gegen DQN kam
zum Teil von schwachen DQN-Voreinstellungen (T34). Mit knappem Budget ist der Standard das beste einzelne
Verfahren (0.67, PPO 0.53, SB3 DQN 0.35), mit dem Zoo-Budget gleichauf mit SB3 DQN. Den Spezialisten je
Umgebung schlägt er nicht: PPO ist auf MountainCar und CartPole besser, und auf Deep Sea löst ein einfacher
Zählbonus ohne probly genauso oft (38 von 40). Für die Bausteine 2 und 3 gibt es erste Fassungen für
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

*Stand 04.12.:* Der Branch `simglucose` hat sich seit dem 01.12. nicht geändert, der Vergleich oben gilt
weiter. Beim Zusammenführen aufpassen: Der Branch ersetzt `README.md` und `.gitignore` im Hauptordner
von probly (rund 680 Zeilen weg) und legt seine Dateien direkt in den Hauptordner statt in einen Unterordner.

## Vergleich mit den Roboter-Branches

Stand: `RobotArm_SlideStop` vom 02.12., `robotic-arm-ball-catching` vom 04.12. Gelesen, nicht selbst
ausgeführt. Die Zahlen stammen aus den READMEs und Ergebnisdateien der Branches.

### SlideStop: derselbe Ansatz in schlank

PyBullet, drei blaue gegen drei graue Pucks. Ein Schritt ist ein ganzer Schuss (45 Kombinationen aus
Winkel und Tempo), eine Episode hat drei Schüsse, die Belohnung kommt am Ende (−3 bis +3). Die README
verweist ausdrücklich auf diesen Branch als Vorbild.

| | Deep Sea | SlideStop |
|---|---|---|
| probly-Methode | `ensemble`, K = 5 | ebenso |
| Mitglieder verschieden halten | Bootstrap-Masken, eigenes Target je Mitglied | ebenso (Masken mit p = 0.8) |
| Aktionswahl | 30 % ε-greedy, dann UCB mit β = 2 | 30 % ε-greedy, dann UCB mit β = 1 |
| Prior-Netze | ja, tragen den Großteil des Gewinns (T4) | **nein** |
| Dueling, Prioritized Replay, Thompson + UCB, εz | ja, im Standard `ens_rainbow` | nein |
| probly-Aufruf | `TorchSample` direkt befüllt | `representer` und `SecondOrderVarianceDecomposition` |
| Budget und Seeds | bis 500.000 Schritte, 30 bis 60 Seeds | 1.200 Schüsse, 3 Seeds |
| Ergebnis (greedy, 30 Testaufstellungen) | gesichert besser als DQN | DQN 0.97, `ens_ucb` 0.42, `ens_eps` −0.01, Zufall −0.53 |

Lesart: Der reine DQN liegt vorn, UCB liegt vor dem Ensemble mit ε-greedy. Mit 3 Seeds ist keiner der
Abstände gesichert. Die Aufgabe braucht kaum tiefe Exploration (drei Schritte, Belohnung immer am Ende),
dort ist von UCB wenig Gewinn zu erwarten. Ein Widerspruch zu Deep Sea ist das nicht.

Was SlideStop helfen könnte: Prior-Netze, mehr Seeds und Schritte. `ShotEnv` ist eine Gymnasium-Umgebung
mit diskreten Aktionen, `UncertaintyDQN(env, uncertainty="ensemble", explore="switch")` sollte also direkt
laufen. Das wäre zugleich der erste Test von `probly_rl` außerhalb dieses Branches (I25).

### Ball-Catching: Unsicherheit wählt die Trainingsdaten

MuJoCo-Roboterarm fängt einen Ball, 7 diskrete Aktionen, Physik zufällig gestört. Der DQN selbst bleibt
unverändert (ε-greedy). probly entscheidet, **auf welchem Szenario trainiert wird**: Aus 8 Kandidaten
spielt ein eingefrorenes Ensemble aus 3 DQNs je 16 Schritte vor. Gewählt wird der Kandidat mit der
höchsten mittleren epistemischen Unsicherheit. Die Unsicherheit entsteht aus Softmax über die Q-Werte
und der Entropie-Zerlegung von probly (`quantify`).

| Testbedingung (je 100 Szenarien) | Zufällige Auswahl | Unsicherste Auswahl |
|---|---|---|
| Nominal | **87 %** | 80 % |
| Bekannte Störungen | **79 %** | 73 % |
| Neue Störungen | **76 %** | 68 % |
| Gesamt | **80.7 %** | 73.7 % |

Ein Ensemble je Methode, also kein Seed-Vergleich. Die unsicherste Auswahl häuft steile Würfe
(64.9 % statt 24.9 % im obersten Viertel) und verringert die Vielfalt der Flugbahnen um etwa 45 %.

Bezüge zu Deep Sea:

1. **Gleicher Befund an anderer Stelle.** Hier hilft σ in der Aktionswahl, σ als Priorität im Replay
   trägt aber nichts bei (I18, T38, T41: +0.00 [−0.07, +0.08]). Ball-Catching findet dasselbe für die
   Szenarienauswahl. Beides heißt: Auf dem Unsichersten zu trainieren reicht allein nicht, dort zu
   handeln schon.
2. **Ihr geplantes Experiment 2** (erst zufällig, dann zunehmend nach Unsicherheit) entspricht der ε-Phase
   hier. T4 spricht dafür: mit ε-Phase 30/30, ohne 26/30 auf 10×10.
3. **Ihr geplantes Experiment 3** (reine Varianz der Q-Werte statt Softmax) ist das Maß, das hier verwendet
   wird. Die Abhängigkeit von der Skala der Q-Werte, die sie gemessen haben, entfällt bei der Varianz.
4. **Vielfalt im Ensemble.** Ihre drei DQNs haben keine Masken und keine Prior-Netze. Ohne Prior ist σ
   auf Deep Sea zusammengefallen (I36). Das könnte ihre Rangfolge der Szenarien verzerren.

### Was daraus für das Endziel folgt

- Ball-Catching zeigt eine vierte Andockstelle: **Auswahl der Trainingsdaten** (Szenarien, Replay-Priorität).
  Vorschlag für den 21.12.: als eigenen Baustein aufnehmen, mit dem Vermerk, dass sie bisher in keinem
  Branch geholfen hat.
- Nur dieser Branch zeigt bisher einen gesicherten Gewinn durch probly. Deep Sea ist aber genau für
  gezielte Exploration gebaut. Die Testreihe (`suite.py`) und Umgebungen aus den anderen Branches sind
  der bessere Maßstab, ob das allgemein gilt.

## Neue Branches und Ergebnisse (Stand 07.12.)

Gelesen am 07.12., nicht selbst ausgeführt. Die Zahlen stammen aus den Ergebnisdateien und Texten der Branches.

### `atari-uncertainty-agent`: ein Agent für alle Atari-Spiele

JAXtari aus Pixeln (84×84 in Farbe, 4 Bilder, alle 18 Aktionen), dieselben Einstellungen für jedes Spiel,
in JAX/Flax. Aufbau (aus `PROGRESS.txt`):
- PQN-artige Updates ohne Target-Netz (LayerNorm), 256 Spiele parallel.
- **8 Köpfe auf einem gemeinsamen Faltungsnetz, jeder mit festem Prior-Netz und eigener Hälfte der Daten.** Das
  ist dasselbe Rezept wie in `deepsea`, aber von Hand gebaut: Die Subensemble-Transformation von probly
  funktioniert laut Branch nicht mit Flax.
- Die Uneinigkeit der Köpfe wird zur Neugier-Belohnung. Ein eigenes Neugier-Netz lernt ihren Wert über viele
  Schritte, also Andockstelle 2 mit Blick in die Zukunft.
- Dazu ein Netz, das den Fehler der Wertschätzung vorhersagt, priorisiertes Replay von Abschnitten und ein
  Gedächtnis für Abschnitte, die zu einer Belohnung geführt haben.

| Spiel | Mensch | Test (64 Spiele, 1 Seed) | Schritte |
|---|---|---|---|
| Pong | 14.6 | 20.25 | ≤ 2,5 Mio. |
| Freeway | 29.6 | 31.08 | ≤ 2,5 Mio. |
| Kangaroo | 3.035 | 8.770 | ≤ 2,5 Mio. |
| Surround | 6.5 | 7.92 | ≤ 2,5 Mio. |
| Skiing | −4.337 | −8.343 | abgebrochen bei 13,9 Mio. |
| Venture (eigene Karten) | 1.188 | 286 | läuft |
| Montezuma (eigene Karten) | 4.753 | 342 | läuft |

Erster Schlüssel in Montezuma (Original-Spiel, binnen 1 Mio. Schritte): 8 Köpfe + Prior + Uneinigkeit 7/8
Versuche, nur Fehler-Netz 2/4.

Bezüge zu `deepsea`:
- **Gleiche Idee, gleicher Befund:** Prior-Netze halten die Köpfe auf Unbekanntem auseinander, die Uneinigkeit
  findet die erste Belohnung (vgl. T4, T12).
- **Überschätzung beim Bootstrappen:** Bootstrapt jeder Kopf von seinem eigenen Maximum, sind die Werte zu
  hoch (gemessen in Montezuma). Deshalb wählt dort das Mittel der Köpfe die nächste Aktion (`--double_q 2`).
  In `deepsea` geprüft (T57): Die Regel kostet dort die Erkundung (Deep Sea 11 statt 19 von 20) und bleibt aus.
- **Für probly:** Subensemble mit Flax ist ein konkreter Fehlerbericht oder Beitrag.
- Freeway: mit Pixeln und 2,5 Mio. Schritten weicht ihr Agent aus (31). Unser Agent mit Objektliste und 50.000
  Schritten läuft nur hoch (etwa 21, T55).
- Es fehlen ein Vergleich ohne Unsicherheit (1 Kopf, ohne Neugier) und mehr als 1 Seed.

### `feature/lunarlander-risk-aware-exploration`: Unsicherheit schadet auf LunarLander

3 DQNs (8 → 64 → 64 → 4), gemeinsamer Replay-Puffer, ohne Masken und ohne Prior-Netze. probly liefert Mittel
und Streuung (`quantify`). Im ε-Zweig wählt der Agent zufällig (Zufall), die Aktion mit der größten Streuung
(probly) oder nach einem Risikomaß (probly + Risiko). 10 gepaarte Seeds, 200.000 Schritte, 50 Test-Starts.

| Ohne Wind | Return | Landungen | schwebt bis Zeitlimit |
|---|---|---|---|
| Zufall | **129.0** | **61.0 %** | 25.2 % |
| probly | 0.5 | 6.4 % | 83.2 % |
| probly + Risiko | −36.6 | 3.0 % | 62.0 % |

Mit Wind: 111.5, 13.6, −100.0. **Das bestätigt unabhängig T54:** Auch in `deepsea` schadet probly auf LunarLander
(Standard mit Zoo-Einstellungen 0.26 gegen 0.77 ohne probly), und ein späterer Wechsel zu UCB hilft nicht. Ihr
Befund liefert die wahrscheinliche Ursache: Der Lander schwebt, weil die unsicherste Aktion meist ein Triebwerk
ist. In `deepsea` geprüft (T56): Unser Lander schwebt nicht, er **stürzt ab**. 79 % der späten
Trainingsepisoden des Standards mit Zoo-Einstellungen enden nach weniger als 200 Schritten (Return um −427,
ohne probly 37 % und −75). Gleiches Ergebnis, andere Ursache.

### `simglucose`: erste Läufe mit und ohne probly

SAC, 1,5 Mio. Schritte, trainiert auf 10 Personen, getestet auf 6 andere. Die Einstellungen sind gleich, nur
Bonus und Fallback sind an oder aus (`config.yaml` der Läufe verglichen).

| Test, 6 neue Personen | Zeit im Zielbereich | unter 70 mg/dl |
|---|---|---|
| SAC + probly (Seed 0) | **90.7 %** | 2.2 % |
| … mit Fallback beim Test | **92.3 %** | 2.3 % |
| SAC ohne probly (Seed 0 / 1) | 82.5 / 81.0 % | 0.0 / 0.5 % |
| Standardtherapie (Basal-Bolus) | 89.2 % | 7.0 % |

Der erste Gewinn durch probly außerhalb von `deepsea`, und zwar an Andockstelle 2 (Bonus). probly ist nur mit
1 Seed ausgewertet. Läufe mit 3 Mio. Schritten und 24 Personen liegen im Repo, aber ohne Auswertung.

### `robotic-arm-ball-catching`: fünf Auswahlregeln

Neu: feste und fallende ε-Anteile, reine Varianz der Q-Werte und eine Regel für Vielfalt. Im Repo liegen nur
die Skripte, keine Ergebnisdateien. Im Bericht-Skript steht fest eingetragen: Die Varianz-Regel erreicht
79.3 % nach 150.000 Schritten und endet bei 70.7 %. Die neuen Regeln entsprechen der ε-Phase und dem Maß in
`deepsea` (geplante Experimente 2 und 3 von oben).

### Querschnitt: dieselben Fragen in mehreren Branches

| Frage | Befund in anderen Branches | Befund in `deepsea` |
|---|---|---|
| Hilft Unsicherheit auf LunarLander? | Nein (LunarLander-Branch): Return 0.5 statt 129, 10 Seeds. Der Lander schwebt (83 % Zeitlimit). | Nein (T54): mit Zoo-Einstellungen 0.26 statt 0.77, 40 Seeds, p = 0.001. Der Lander stürzt ab (T56). Mit unseren Voreinstellungen kein Schaden (0.48 gegen 0.49). Ein Regler als Fallback rettet den Standard nicht (T57: −0.07 statt 0.46), hilft aber DQN im Test (0.96). |
| Braucht es Prior-Netze? | Atari: erster Schlüssel in Montezuma 7/8 mit Prior, 6/8 ohne. | Ja: Deep Sea 15×15 22/30 mit Prior, 7/30 ohne; ohne Prior fällt σ zusammen (T4, I36). |
| Köpfe auf einem gemeinsamen Rumpf? | Atari: 8 Köpfe auf einem Rumpf mit Prior und Masken, trägt dort. | Subensemble 7 bis 8/10 statt 10/10 auf Deep Sea 10×10, σ fällt viermal tiefer, nicht gesichert (T3). |
| Unsicherheit in der Aktionswahl oder als Belohnung? | Atari: als Belohnung mit eigenem Neugier-Netz. simglucose: Bonus, Zeit im Zielbereich 90.7 % statt 82.5 % (1 Seed). | Bei DQN Aktionswahl besser (15×15: 21/30 gegen 5/30, T7). Bei PPO wirkt der Bonus (9/10 statt 2/10, T33). Unsicherheit im Lernziel schadet (T22). |
| Auf dem Unsichersten üben? | Ball-Catching: Szenarienauswahl 73.7 % statt 80.7 %. | σ in der Replay-Priorität: +0.00 [−0.07, +0.08] (T41). |
| Erst zufällig, dann nach Unsicherheit? | Ball-Catching: Regeln mit festem und fallendem ε, Ergebnisse noch nicht im Repo. | Ja: Deep Sea 10×10 28/30 mit ε-Phase, 19/30 mit UCB von Anfang an (ohne Prior), 30/30 gegen 26/30 mit Prior (T4). Länge 10 bis 50 % unkritisch (T15). |
| Welches Maß? | Ball-Catching: Entropie über Softmax, neu Varianz. LunarLander: Streuung. | Streuung der Q-Werte. Normieren hilft nicht, kein β passt allen Umgebungen (T25). |
| Freeway | Atari: 31.08 aus Pixeln, 2,5 Mio. Schritte, 1 Seed. | Etwa 21 (nur hochlaufen) aus der Objektliste, 50.000 Schritte, 10 Seeds; Standard am verlässlichsten (T55). |
| Überschätzung beim Bootstrappen | Atari: gemessen, Abhilfe: das Mittel der Köpfe wählt die nächste Aktion. | Mittel-Regel getestet (T57): kostet die Erkundung, Deep Sea 11 statt 19 von 20, MountainCar 4 statt 15 von 20 oben; CartPole und LunarLander etwas besser, nicht gesichert. Bleibt aus. |
| Sicherheits-Fallback | simglucose: 92.3 % statt 90.7 % Zeit im Zielbereich mit Fallback beim Test. | Getestet in DQN auf LunarLander (T57): Fallback nach σ schadet dem Standard (−0.07 statt 0.46) und ist nicht besser als ein zufälliger mit gleicher Rate. DQN ohne probly mit Regler auch im Test: 0.96, 13 von 20 gelandet. |
| Wie belastbar? | Atari 1 Seed ohne Vergleich, simglucose 1 gegen 2 Seeds, Ball-Catching 1 Ensemble je Regel, LunarLander 10 gepaarte Seeds. | 20 bis 60 Seeds mit Konfidenzintervall, dazu Vergleich mit extern abgestimmten Verfahren (T54) und gleichem Tuning (T16). |

### Was daraus folgt

- **Mit Unsicherheit besser:** `deepsea` (gesichert, gegen dasselbe ohne probly) und `simglucose` (1 Seed).
  **Schlechter:** LunarLander in zwei Branches und die Szenarienauswahl in Ball-Catching. Atari zeigt mit
  derselben Idee ohne probly starke Ergebnisse, aber ohne Vergleich.
- Gemeinsame Lesart für die Vorstellung: Unsicherheit hilft beim Finden seltener Belohnungen (Deep Sea,
  Montezuma, Glukose-Bonus) und schadet, wo die Aufgabe vor allem Ruhe (LunarLander) oder Vielfalt
  (Ball-Catching) verlangt.
- LunarLander und Freeway gibt es jetzt in zwei Branches. Sie bieten sich für eine gemeinsame Testreihe an.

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
| I7 Gleiches Tuning für alle | erledigt: keine getunte Einstellung gesichert besser als ihre Voreinstellung, Standard − DQN bleibt +0.47 (T16) | T16 |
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
