# Versuch 2026-12-02: Testreihe, Ausgangslage

**Kurz:** Erste Messung auf der Testreihe `suite.py` mit 6 Umgebungen und 5 Seeds. ε → UCB + Prior hat
den höchsten Gesamtwert (IQM 0.41 gegen 0.26 bei DQN), die Intervalle überlappen aber. Die
Ensemble-Varianten helfen dort, wo Exploration zählt (Deep Sea, Acrobot, MountainCar). UCB von Anfang
an schadet auf CartPole deutlich. Die Zeile „schadet nirgends“ schlägt bei Glukose für alle Varianten
an; das ist hier Seed-Glück von DQN, kein echter Schaden. **Nachgeschärft (T28, unten):** Mit 10 Seeds
für Glukose und LunarLander und einem Test hinter „schadet“ bleibt für ε → UCB + Prior kein Schaden
übrig; UCB ohne ε-Phase schadet auf CartPole und LunarLander, Bootstrapped DQN + Prior auf LunarLander.

Gehört zu: Todo T24 in [`TODO.md`](../../TODO.md), Idee I39 in [`IDEEN.md`](../../IDEEN.md).

## Frage

Wo stehen die bisherigen Varianten, wenn man nicht nur auf Deep Sea schaut? Und taugt die Testreihe
als Maßstab für spätere Verbesserungen?

## Aufbau

- Umgebungen und Schritte: Deep Sea 15×15 (30.000), MountainCar (50.000), Acrobot (30.000), CartPole
  (20.000), LunarLander (50.000), Glukose adolescent#001 (20.000). Seeds 0 bis 4.
- Varianten: `dqn` (Basis), `ens_eps`, `ens_switch_prior`, `ens_ucb_prior`, `boot_prior`.
- Normierung je Umgebung: untere Referenz = 0, obere = 1 (Tabelle unten). Gesamtwert: IQM über alle
  30 Läufe einer Variante, 95-%-Intervall aus nach Umgebungen geschichtetem Bootstrap.
- „Schadet“: normierter Mittelwert mehr als 0.1 unter DQN.
- Nachrechnen im Ordner `deepsea_rl`: `python suite.py` (47 Minuten auf 10 Kernen). Ergebnisse,
  `summary.txt` und `summary.json` in `results/suite/short/`.
- Kontrolle: Die Glukose-Läufe sind bitgleich mit denselben Seeds aus `results/agents/glucose_short`.

## Ergebnisse

### Gesamtwert

| Variante | IQM Ende | 95-%-Intervall | IQM Kurve |
|---|---|---|---|
| DQN ε-greedy | 0.26 | [0.16, 0.42] | 0.24 |
| Ensemble ε-greedy | 0.28 | [0.18, 0.39] | 0.24 |
| **Ensemble ε → UCB + Prior** | **0.41** | [0.26, 0.56] | **0.34** |
| Ensemble UCB + Prior | 0.37 | [0.18, 0.58] | 0.27 |
| Bootstrapped DQN + Prior | 0.34 | [0.21, 0.50] | 0.23 |

### Je Umgebung (Return ohne Zufall am Ende, Mittel über 5 Seeds; p: Mann-Whitney gegen DQN)

| Umgebung | DQN | Ens. ε | Ens. ε → UCB + Prior | Ens. UCB + Prior | Boot. + Prior |
|---|---|---|---|---|---|
| Deep Sea 15×15 (gelöst) | 1/5 | 1/5 | **4/5** (p = 0.25) | 3/5 | 1/5 |
| MountainCar | −200.0 | −200.0 | −188.7 | **−174.3** (p = 0.18) | −182.4 |
| Acrobot | −338.6 | −289.9 | −171.3 (p = 0.13) | **−142.3** (p = 0.06) | −145.5 (p = 0.03) |
| CartPole | 180.1 | 185.5 | 160.3 | **54.7 (p = 0.01)** | **260.6** |
| LunarLander | **25.8** | −0.5 | 1.5 | −23.2 | −62.8 (p = 0.06) |
| Glukose | **458.5** | 425.9 | 436.7 (p = 0.06) | 435.4 | 423.9 |
| Zeit je Lauf (Glukose / sonst) | 480 s / 14–34 s | 515 s / 49–135 s | 570 s / 75–205 s | 582 s / 75–213 s | 412 s / 81–205 s |

Referenzen (unten / oben): Deep Sea 0 / 1; MountainCar −200 / −110; Acrobot −500 / −100; CartPole
20 / 475; LunarLander −200 / 200; Glukose 437.6 (feste Grundrate) / 480.

### „Schadet nirgends“ gegen DQN

| Variante | Ergebnis | deutlich besser in |
|---|---|---|
| Ensemble ε | Glukose −0.77 | 1 von 6 |
| Ensemble ε → UCB + Prior | Glukose −0.51 | 3 von 6 |
| Ensemble UCB + Prior | CartPole −0.28, LunarLander −0.12, Glukose −0.54 | 3 von 6 |
| Bootstrapped DQN + Prior | LunarLander −0.22, Glukose −0.82 | 3 von 6 |

## Was man daraus ablesen kann

- **ε → UCB + Prior ist insgesamt vorn, aber nicht gesichert.** Höchster IQM am Ende und über die Kurve.
  Mit 5 Seeds überlappen die Intervalle mit DQN.
- **Exploration hilft, wo Exploration gebraucht wird.** Deep Sea, Acrobot und MountainCar gewinnen
  durch Ensemble + Prior. DQN kommt in MountainCar in keinem Seed nach oben.
- **UCB von Anfang an schadet auf CartPole** (54.7 gegen 180.1, p = 0.01). Mit ε-Phase vorweg ist der
  Schaden weg (160.3). Die ε-Phase ist also nicht nur auf Deep Sea nützlich (siehe auch
  [UCB oder Prior?](2026-12-02_ucb_oder_prior.md)).
- **LunarLander und CartPole sind im Budget `short` unfertig.** Normiert liegen alle zwischen 0.3 und
  0.6. Die Testreihe misst bei diesem Budget vor allem Exploration, kaum Steuerungsqualität.
- **Glukose: der Schaden ist Seed-Glück.** DQN hat bei Seeds 0 bis 4 gute Läufe (Mittel 458.5); mit
  den Seeds 0 bis 9 aus der früheren Messung liegt DQN bei 435 und ε → UCB + Prior bei 439.5. Weil die
  untere Referenz (feste Grundrate, 437.6) so nah an der oberen liegt, reichen dort wenige Punkte Return
  für einen großen normierten Unterschied.
- **Kein Agent schlägt den festen Regler sicher.** Über 10 Seeds liegen DQN (435) und ε → UCB + Prior
  (439.5) bei Glukose um die feste Grundrate (437.6), Bootstrapped DQN + Prior darunter (397.6).
- **Kosten:** Die Ensembles brauchen 4- bis 6-mal so lange wie DQN (bei Glukose dominiert der Simulator,
  dort kaum Unterschied).

## Was an der Testreihe zu ändern ist

| Problem | Vorschlag |
|---|---|
| 5 Seeds sind für Glukose und LunarLander zu wenig (große Streuung) | dort 10 Seeds, oder überall 10 |
| „Schadet“ mit fester Schwelle 0.1 schlägt bei Glukose auf Rauschen an | Schwelle relativ zur Streuung der Basis, oder nur melden, wenn ein Test (Mann-Whitney) es stützt |
| CartPole und LunarLander im Budget `short` unfertig | Budget erhöhen oder in der Deutung als „Exploration-Testreihe“ führen |
| Freeway fehlt (keine Sprites) | `python -m jaxtari.install_sprites`, dann mit `--envs` dazunehmen |

## Nachgeschärft (T28, 02.12.)

Änderungen an `suite.py`:

- **Seeds je Umgebung:** Glukose und LunarLander 10 Seeds, die anderen 5 (`SEEDS_PER_ENV`).
- **„schadet“ nur mit Test:** normierter Mittelwert mehr als 0.1 unter der Basis **und** einseitiger
  Mann-Whitney-Test mit p < 0.05. Liegt nur der Mittelwert darunter, heißt es „Verdacht“. Analog zählt
  „gesichert besser“ nur mit Test. Neue Einstellung `--alpha`.
- **Budget geprüft, unverändert gelassen:** CartPole schwankt bei DQN schon ab 2.000 Schritten zwischen
  180 und 280, mehr Schritte helfen dort wohl nicht (eher Stabilität der Einstellungen). LunarLander
  steigt am Ende noch; ein Budget von 200.000 bis 300.000 wäre 6-mal so teuer und ist als T14 geplant.

Nachgerechnet: Seeds 5 bis 9 für Glukose und LunarLander, alle 5 Varianten (50 Läufe, 31 Minuten).
Die Glukose-Läufe stimmen mit `results/agents/glucose_short` überein.

| Variante | IQM Ende | 95-%-Intervall | IQM Kurve | schadet (gegen DQN) | Verdacht |
|---|---|---|---|---|---|
| DQN ε-greedy | 0.28 | [0.19, 0.41] | 0.25 | | |
| Ensemble ε-greedy | 0.32 | [0.23, 0.42] | 0.26 | nirgends | |
| **Ensemble ε → UCB + Prior** | **0.39** | [0.30, 0.46] | **0.34** | **nirgends** | |
| Ensemble UCB + Prior | 0.30 | [0.17, 0.47] | 0.21 | CartPole (p = 0.006), LunarLander (p = 0.016) | Glukose |
| Bootstrapped DQN + Prior | 0.29 | [0.19, 0.43] | 0.20 | LunarLander (p = 0.001) | Glukose |

Glukose und LunarLander mit 10 Seeds (Return ohne Zufall am Ende):

| Variante | Glukose Mittel | Median | Std. | LunarLander Mittel | Median | Std. |
|---|---|---|---|---|---|---|
| DQN | 435.0 | 454.5 | 48.4 | 7.4 | −13.3 | 63.9 |
| Ensemble ε | 434.3 | 449.5 | 43.7 | −3.6 | −4.3 | 9.8 |
| ε → UCB + Prior | **439.5** | 442.3 | **16.9** | −2.5 | −4.6 | **7.8** |
| UCB + Prior | 423.8 | 436.9 | 43.1 | −42.9 | −49.5 | 60.2 |
| Bootstrapped DQN + Prior | 397.6 | 412.2 | 70.0 | −72.5 | −79.9 | 38.4 |

**Was sich ändert:**

- **ε → UCB + Prior schadet nirgends** und hat weiter den höchsten Gesamtwert; das Intervall ist enger
  geworden ([0.30, 0.46]), überlappt aber noch mit DQN ([0.19, 0.41]). In keiner Umgebung ist es mit
  5 bzw. 10 Seeds *gesichert* besser.
- **Es ist das stabilste Verfahren:** auf Glukose und LunarLander die kleinste Streuung über die Seeds.
- **UCB ohne ε-Phase schadet bei dichter Belohnung** (CartPole, LunarLander), Bootstrapped DQN + Prior
  auf LunarLander. Beides jetzt mit Test gestützt.

## Für die Arbeit

Erste Antwort auf die Frage „funktioniert es außerhalb von Deep Sea?“: Ensemble + Prior mit ε → UCB
hilft in den Umgebungen mit dünner Belohnung und schadet in den anderen nicht messbar, solange die
ε-Phase dabei ist. UCB von Anfang an kann bei dichter Belohnung schaden (CartPole). Mit 5 Seeds ist das
eine Tendenz, kein Beweis.
