# Versuch 2026-12-02: Subensemble mit mitlernendem Rumpf

**Kurz:** Ein Rumpf mit K Köpfen statt K ganzer Netze, wie im Meeting gewünscht. Auf Deep Sea 10×10 löst
das Subensemble 7/10 (K = 5) und 8/10 (K = 3) statt 10/10 beim Ensemble; mit 10 Seeds nicht
signifikant. Deutlich ist ein anderer Befund: σ fällt in der zweiten Hälfte etwa viermal tiefer als
beim Ensemble. Die Köpfe auf dem gemeinsamen Rumpf werden sich schnell einig.

Gehört zu: Todo T3 in [`TODO.md`](../../TODO.md), Idee I19 in [`IDEEN.md`](../../IDEEN.md).

## Frage

Reicht ein gemeinsamer, mitlernender Rumpf mit K Köpfen für die Exploration, oder braucht es K
unabhängige Netze? Ein Subensemble wäre billiger und passt zu größeren Netzen in anderen Teilprojekten.

## Was eingebaut wurde

- `train_backbone` (Standard aus): Der Adapter holt den Rumpf aus probly's eingefrorener Hülle
  (`_FrozenBackbone`), alle Köpfe teilen ihn, er lernt mit. Der Rumpf läuft einmal je Vorwärtslauf.
- Prior je Kopf: ein festes Zufallsnetz auf der Eingabe, mit eigenen Gewichten je Kopf.
- Variante `sub_switch_prior`: wie `ens_switch_prior` (30 % ε-greedy, dann UCB, β = 2, Prior 3),
  aber als Subensemble. Code: `probly_rl/adapters/subensemble.py`, Commit `fe4ca2f`.

## Aufbau

- Deep Sea 10×10, 10.000 Schritte, Seeds 0 bis 9.
- Netz: eine verdeckte Schicht mit 64 Einheiten. Beim Subensemble ist sie der Rumpf, jeder Kopf ist
  eine lineare Schicht (64 → 2).
- Vergleich: `ens_switch_prior` mit denselben Seeds aus `results/agents/deepsea10`.
- Nachrechnen im Ordner `deepsea_rl`:
  ```sh
  python benchmark.py --envs deepsea10 --variants sub_switch_prior --seeds $(seq 0 9) --steps 10000 --out results/agents/deepsea10
  python benchmark.py --envs deepsea10 --variants sub_switch_prior --seeds $(seq 0 9) --steps 10000 --num-members 3 --out results/subensemble/k3
  ```

## Ergebnisse

| Einstellung | gelöst | gelöst ab (Median) | erstes Ziel (Median) | Zeit je Lauf | Fisher p |
|---|---|---|---|---|---|
| **Ensemble, K = 5 (Basis)** | **10/10** | 4.500 | 2.395 | 23 s | |
| Subensemble, K = 5 | 7/10 | 4.000 | 3.090 | 19 s | 0.21 |
| Subensemble, K = 3 | 8/10 | 3.000 | 1.455 | 16 s | 0.47 |

Mittleres σ der besuchten Zustände, je Zehntel des Budgets (Mittel über 10 Seeds):

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ensemble, K = 5 | 0.129 | 0.075 | 0.047 | 0.042 | 0.049 | 0.034 | 0.024 | 0.024 | 0.027 | 0.028 |
| Subensemble, K = 5 | 0.133 | 0.080 | 0.048 | 0.035 | 0.023 | 0.012 | 0.010 | 0.007 | 0.007 | 0.007 |
| Subensemble, K = 3 | 0.126 | 0.068 | 0.043 | 0.028 | 0.027 | 0.014 | 0.010 | 0.009 | 0.008 | 0.008 |

## Was man daraus ablesen kann

- **Etwas schlechter, aber nicht signifikant.** 7/10 und 8/10 gegen 10/10. Mit 10 Seeds bleibt offen,
  ob das Subensemble wirklich schlechter ist.
- **σ bricht ein, sobald UCB übernimmt.** Bis etwa 40 % des Budgets ist σ gleich groß; danach fällt es
  beim Subensemble auf rund ein Viertel des Ensemble-Werts. UCB hat dann kaum noch etwas, dem es folgen
  kann.
- **Kaum billiger.** 19 s statt 23 s je Lauf. Bei einem Netz mit nur einer verdeckten Schicht ist der
  Rumpf ein kleiner Teil der Rechnung; der Vorteil wächst erst mit größeren Netzen.
- **K = 3 reicht ungefähr so weit wie K = 5.** Das passt zum Meeting-Vorschlag „3 Köpfe“.

## Vermutete Gründe

1. **Gemeinsame Merkmale machen die Köpfe ähnlich.** Der Rumpf lernt Merkmale aus den Daten aller Köpfe.
   Die Köpfe sind danach nur noch lineare Abbildungen derselben Merkmale und unterscheiden sich wenig.
2. **Der Prior hält σ nicht hoch genug.** Er wirkt auf der Eingabe und bleibt fest, aber die gelernten
   Köpfe gleichen ihn im besuchten Bereich aus. Beim Ensemble kommen zur Prior-Vielfalt noch K
   verschiedene Rümpfe dazu.

## Nächste Versuche

| Vermutung | Versuch | Einstellung |
|---|---|---|
| 1 | größere Köpfe (zwei Schichten je Kopf) | neue Einstellung `head_layers` nötig |
| 1, 2 | größerer Prior | `--prior-scale 6` |
| | 30 Seeds, damit die Aussage hält | `--seeds $(seq 0 29)` |
| | Deep Sea 15×15 | wie oben mit `--envs deepsea15 --steps 30000` |

## Für die Arbeit

Ein Subensemble ist auf diesem kleinen Netz kaum billiger und hält die Unsicherheit schlechter aufrecht.
Für die anderen Teilprojekte mit großen, vortrainierten Netzen kann es trotzdem der richtige Weg sein;
dann aber mit Blick auf σ: Wenn die Köpfe sich zu schnell einig werden, hilft UCB nicht mehr.
