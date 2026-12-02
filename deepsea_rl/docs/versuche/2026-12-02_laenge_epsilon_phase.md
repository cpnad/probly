# Versuch 2026-12-02: Länge der ε-Phase

**Kurz:** Die ε-Phase vor UCB ist nach den bisherigen Versuchen der Baustein, der UCB robust macht. Wie
lang muss sie sein? Auf der Testreihe liegen 10 %, 20 %, 30 % und 50 % des Budgets nah beieinander;
keine Länge schadet irgendwo. **10 % hat den höchsten Gesamtwert** (IQM 0.47 gegen 0.39 mit 30 %) und ist
in Acrobot und MountainCar am zuverlässigsten, mit 5 bzw. 10 Seeds aber nicht gesichert.

Gehört zu: Todo T15 in [`TODO.md`](../../TODO.md) (erster Teil: `switch_frac`), Idee I6 in
[`IDEEN.md`](../../IDEEN.md). Anlass: [UCB oder Prior?](2026-12-02_ucb_oder_prior.md),
[Testreihe](2026-12-02_testreihe_ausgangslage.md) und [β normalisieren](2026-12-02_beta_normalisieren.md)
zeigen alle, dass UCB ohne ε-Phase schaden kann und mit ε-Phase nirgends schadet.

## Aufbau

- Variante `ens_switch_prior` (Ensemble K = 5, Prior 3, UCB mit β = 2 nach der ε-Phase).
- Länge der ε-Phase: 10 %, 20 %, 30 % (bisheriger Standard) und 50 % des Budgets. `switch_frac` und
  `eps_decay_frac` werden gemeinsam verschoben, damit ε genau am Ende der Phase bei 0.05 ankommt.
- Testreihe `suite.py`, Seeds wie in T28 (Glukose und LunarLander 10, sonst 5). Die 30-%-Läufe stammen
  aus der Ausgangslage.
- Nachrechnen im Ordner `deepsea_rl` (52 Minuten auf 10 Kernen):
  ```sh
  python suite.py --basis ens_switch_prior --setups ens_switch_prior \
    "ens_switch_prior:switch_frac=0.1,eps_decay_frac=0.1" \
    "ens_switch_prior:switch_frac=0.2,eps_decay_frac=0.2" \
    "ens_switch_prior:switch_frac=0.5,eps_decay_frac=0.5"
  ```
  Bericht: `results/suite/short/summary_t15.txt` (und `.json`).

## Ergebnisse

### Gesamtwert

| ε-Phase | IQM Ende | 95-%-Intervall | IQM Kurve | schadet gegen 30 % |
|---|---|---|---|---|
| **10 %** | **0.47** | [0.38, 0.55] | 0.34 | nirgends |
| 20 % | 0.40 | [0.32, 0.46] | 0.34 | nirgends (Verdacht: MountainCar, p = 0.21) |
| 30 % (Basis) | 0.39 | [0.30, 0.46] | 0.34 | |
| 50 % | 0.41 | [0.33, 0.46] | 0.33 | nirgends |

### Je Umgebung (Return ohne Zufall am Ende, Mittel über die Seeds)

| Umgebung | 10 % | 20 % | 30 % | 50 % | zum Vergleich DQN |
|---|---|---|---|---|---|
| Deep Sea 15×15 (gelöst) | 4/5 | 4/5 | 4/5 | 4/5 | 1/5 |
| MountainCar | **−174.7** (4 von 5 Seeds kommen nach oben) | −200.0 | −188.7 | −190.8 | −200.0 |
| Acrobot | **−100.5** (kein Seed scheitert) | −180.4 | −171.3 | −171.6 | −338.6 |
| CartPole | 170.7 | 186.3 | 160.3 | **190.6** | 180.1 |
| LunarLander (10 Seeds) | −6.9 | −10.4 | −2.5 | **0.7** | 7.4 |
| Glukose (10 Seeds) | **443.1** | 443.0 | 439.5 | 436.3 | 435.0 |

Deep Sea 15×15 im Detail: Seed 0 scheitert bei jeder Länge, die anderen vier lösen immer. Das erste Ziel
kommt mit 10 % im Median nach 8.505 Schritten, mit 30 % nach 9.383.

## Was man daraus ablesen kann

- **Die Länge ist wenig empfindlich.** Zwischen 10 % und 50 % schadet keine Einstellung irgendwo, die
  Gesamtwerte überlappen. Wichtig ist, *dass* es eine ε-Phase gibt (ohne: CartPole 35 bis 55 statt 160 bis 190).
- **Kurz ist eher besser.** 10 % hat den höchsten Gesamtwert, löst Acrobot in allen Seeds (bei den
  anderen Längen scheitert je ein Seed) und kommt in MountainCar am häufigsten nach oben. UCB bekommt
  mehr vom Budget, und das hilft in den Umgebungen mit dünner Belohnung.
- **Dichte Belohnung mag es länger.** CartPole und LunarLander liegen mit 50 % leicht vorn. Die
  Unterschiede sind klein und nicht gesichert.
- **Deep Sea ist unempfindlich:** dieselben vier Seeds lösen bei jeder Länge.

## Nächste Schritte

| Frage | Versuch |
|---|---|
| Hält der Vorsprung von 10 %? | 10 % und 30 % mit 10 Seeds überall (etwa 40 Minuten) |
| Geht es noch kürzer? | 5 % und 2 % |
| Muss die Länge fest sein? | adaptiv umschalten, z. B. nach der ersten Belohnung oder wenn σ fällt (I15) |
| Neuer Standard? | erst nach der Bestätigung mit 10 Seeds; alte Ergebnisse bleiben mit 30 % gültig |

## Für die Arbeit

Die ε-Phase muss nicht genau eingestellt werden: Zwischen 10 % und 50 % des Budgets bleibt das Verfahren
robust über alle sechs Umgebungen. Eine kurze Phase von 10 % gibt UCB mehr Zeit und liegt in der Tendenz
vorn.
