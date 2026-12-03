# Versuch 2026-12-03: Bestätigung mit 10 Seeds (T30)

**Kurz:** Die vier besten Kombinationen aus [Kombinationen](2026-12-03_kombinationen.md) und die
10-%-ε-Phase aus [Länge der ε-Phase](2026-12-02_laenge_epsilon_phase.md) liefen jetzt mit 10 Seeds auf
allen sechs Umgebungen. **Alle fünf schaden nirgends und liegen im Gesamtwert über der Basis.** Die
Basis hat IQM 0.43, die fünf liegen zwischen 0.52 und 0.56. Die Intervalle überlappen aber weiter
knapp. Mit 10 Seeds neu gesichert ist **εz-greedy auf MountainCar** (8 statt 3 Seeds kommen nach
oben, p = 0.012), ebenso die **10-%-ε-Phase auf MountainCar** (p = 0.045). Dueling und Thompson + UCB
lösen Deep Sea 15×15 in 10 von 10 Seeds, die Basis in 8.

Gehört zu: Todo T30 in [`TODO.md`](../../TODO.md).

## Aufbau

- Basis `ens_switch_prior` (Ensemble K = 5, Prior 3, 30 % ε-Phase, danach UCB β = 2) und DQN zum
  Vergleich.
- Geprüft wurden Dueling, εz-greedy (μ = 2), Thompson + UCB nach der ε-Phase, Prioritized Replay mit
  σ in der Priorität und die 10-%-ε-Phase.
- Testreihe `suite.py` mit Seeds 0 bis 9 überall. Für Deep Sea, MountainCar, Acrobot und CartPole
  kamen die Seeds 5 bis 9 neu dazu, Glukose und LunarLander hatten schon 10.
- Nachrechnen im Ordner `deepsea_rl` (28 Minuten auf 10 Kernen, 140 neue Läufe), Teil A von
  `run_nacht.sh`:
  ```sh
  python suite.py --name summary_bestaetigung --basis ens_switch_prior --seeds 0 1 2 3 4 5 6 7 8 9 \
    --setups ens_switch_prior "ens_switch_prior:dueling=1" "ens_switch_prior:eps_repeat_mu=2.0" \
    "ens_switch_prior:directed=thompson_ucb" "ens_switch_prior:per_alpha=0.6" \
    "ens_switch_prior:switch_frac=0.1,eps_decay_frac=0.1" dqn
  ```
  Bericht: `results/suite/short/summary_bestaetigung.txt` (und `.json`).

## Ergebnisse

### Gesamtwert

| Einstellung | IQM Ende | 95-%-Intervall | IQM Kurve | schadet | gesichert besser |
|---|---|---|---|---|---|
| **Basis ε → UCB + Prior** | 0.43 | [0.33, 0.52] | 0.36 | | |
| + Dueling | **0.56** | [0.49, 0.62] | 0.32 | nirgends | Glukose (p = 0.003) |
| + εz-greedy | 0.53 | [0.46, 0.59] | 0.34 | nirgends | **MountainCar (p = 0.012)**, Glukose (p = 0.027) |
| Thompson + UCB nach ε | 0.53 | [0.47, 0.60] | **0.39** | nirgends | Glukose (p = 0.027) |
| 10 % ε-Phase | 0.53 | [0.42, 0.62] | 0.33 | nirgends | **MountainCar (p = 0.045)** |
| + Prioritized Replay | 0.52 | [0.43, 0.59] | 0.37 | nirgends | – |
| *DQN* | 0.24 | [0.17, 0.33] | 0.21 | Deep Sea, MountainCar | – |

### Je Umgebung (Return ohne Zufall am Ende, 10 Seeds)

| Einstellung | Deep Sea 15 gelöst | MountainCar (Seeds oben) | Acrobot (gescheitert) | CartPole | LunarLander | Glukose |
|---|---|---|---|---|---|---|
| **Basis** | 8/10 | −189.9 (3) | −155.0 (1) | 186.0 | −2.5 | 439.5 |
| + Dueling | **10/10** | −184.8 (3) | −147.1 (1) | 177.7 | −10.0 | **459.4** |
| + εz-greedy | 8/10 | **−164.0 (8)** | **−90.6** (0) | 172.1 | −31.7 | 455.1 |
| Thompson + UCB nach ε | **10/10** | −193.9 (3) | −172.2 (1) | **213.7** | −0.1 | 455.1 |
| 10 % ε-Phase | 7/10 | −174.8 (7) | −99.7 (0) | 209.9 | −6.9 | 443.1 |
| + Prioritized Replay | 8/10 | −176.9 (5) | −97.6 (0) | 179.3 | −0.1 | 438.3 |
| *DQN* | 1/10 | −200.0 (0) | −238.9 (3) | 174.1 | 7.4 | 435.0 |

## Was man daraus ablesen kann

- **Die Vorsprünge halten, sind aber klein.** Mit doppelt so vielen Seeds bleibt jede der fünf
  Einstellungen über der Basis und schadet nirgends. Die Intervalle überlappen aber noch mit dem der
  Basis. Keine Einstellung ist über alle Umgebungen zusammen gesichert besser.
- **Es gibt zwei Gruppen.** εz-greedy, Prioritized Replay und die 10-%-ε-Phase helfen dort, wo man
  lange suchen muss: MountainCar und Acrobot, kein Seed scheitert auf Acrobot. Dueling und
  Thompson + UCB helfen bei Deep Sea (10/10) und bei Glukose. Die Gruppen ergänzen sich, deshalb ist
  der Versuch „Bausteine zusammen“ (T31) sinnvoll.
- **εz-greedy hat einen Preis.** Auf LunarLander kostet es weiterhin etwa 0.07 (−31.7 statt −2.5),
  knapp unter der Schwelle für „schadet“. Die anderen vier kosten dort nichts.
- **Das Glukose-Ergebnis ist mit Vorsicht zu lesen.** Glukose hatte schon 10 Seeds. Diese Läufe sind
  dieselben wie in [Kombinationen](2026-12-03_kombinationen.md), sie wurden also nicht neu
  bestätigt. Gesichert neu sind nur die beiden MountainCar-Ergebnisse.
- **Deep Sea 10/10 gegen 8/10** ist für sich nicht gesichert (Fisher p = 0.47). Die Prüfung mit 30 Seeds
  steht noch aus.

## Nachtrag: IQM-Differenz zur Basis

`suite.py` gibt seit dem Morgen des 03.12. die IQM-Differenz zur Basis mit 95-%-Bootstrap-Intervall
aus (Seeds je Umgebung und Einstellung neu gezogen). Das ist schärfer als der Vergleich zweier
Intervalle, die sich überlappen:

| Einstellung | IQM-Differenz | 95-%-Intervall |
|---|---|---|
| + Dueling | +0.13 | **[+0.01, +0.25]** |
| + εz-greedy | +0.10 | [−0.02, +0.22] |
| Thompson + UCB nach ε | +0.10 | [−0.01, +0.23] |
| + Prioritized Replay | +0.09 | [−0.03, +0.21] |
| 10 % ε-Phase | +0.09 | [−0.04, +0.23] |
| *DQN* | −0.19 | [−0.31, −0.06] |

Nur Dueling ist damit über alle Umgebungen zusammen knapp gesichert besser. Achtung: Der Test wurde
nachträglich eingeführt, und es gibt mehrere Vergleiche.

## Nächste Schritte

| Frage | Versuch |
|---|---|
| Addieren sich die beiden Gruppen? | T31: Dueling + Prioritized Replay + Thompson + UCB, mit εz-greedy und 10-%-ε-Phase |
| Hilft Dueling / Thompson + UCB auf Deep Sea wirklich? | Deep Sea 15×15 mit 30 Seeds |
| Glukose neu bestätigen | Seeds 10 bis 19 für Glukose |

## Für die Arbeit

Auf ε → UCB + Prior lassen sich fünf übliche Erweiterungen setzen, ohne dass die Robustheit leidet.
Jede hebt den Gesamtwert leicht an, von 0.43 auf 0.52 bis 0.56. Mit 10 Seeds gesichert ist bisher nur
der Gewinn auf MountainCar durch längere Zufallsfolgen (εz-greedy) oder eine kürzere ε-Phase.
