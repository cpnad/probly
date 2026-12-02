# Versuch 2026-12-02: β normalisieren

**Kurz:** σ ist je Umgebung verschieden groß (Deep Sea etwa 0.02, CartPole 0.4 bis 1, LunarLander 1
bis 4). Die Idee: σ durch seinen laufenden Mittelwert teilen, damit ein β überall passt. Im Vorlauf auf
Deep Sea 10×10 und CartPole (UCB ohne ε-Phase) gibt es **kein β, das beiden gerecht wird**: Was Deep Sea
löst, schadet CartPole, und umgekehrt. Die Normalisierung verschiebt nur den Kompromiss. Die volle
Testreihe wurde deshalb nicht gerechnet.

Gehört zu: Todo T25 in [`TODO.md`](../../TODO.md), Idee I15 in [`IDEEN.md`](../../IDEEN.md). Anlass:
In der [Testreihe](2026-12-02_testreihe_ausgangslage.md) schadet UCB ohne ε-Phase auf CartPole und
LunarLander.

## Was eingebaut wurde

Einstellung `ucb_scale` (Standard `"none"`, mit dem alle früheren Ergebnisse bitgleich bleiben; geprüft an
`ens_switch_prior` und `ens_ucb_prior`, Deep Sea 10×10, Seed 0):

| `ucb_scale` | Aktionswahl | Bedeutung von β |
|---|---|---|
| `none` | argmax Q̄ + β·σ | Bonus in Einheiten von Q, wie bisher |
| `sigma` | argmax Q̄ + β·min(σ/σ̄, clip) | wie der Explorations-Bonus im Glukose-Wrapper; Bonus ohne Einheit |
| `gap` | argmax Q̄ + β·ḡ·min(σ/σ̄, clip) | β = 1: typische Unsicherheit ist einen typischen Abstand zwischen den Aktionen wert |

- σ̄: laufender Mittelwert von σ über die besuchten Zustände; ḡ: laufender Mittelwert des Abstands
  zwischen bester und zweitbester Aktion (Q̄). Beide als gleitender Mittelwert mit
  `ucb_scale_momentum = 0.001` (etwa die letzten 1.000 Schritte), schon während der ε-Phase
  mitgeführt. `ucb_scale_clip = 3`.
- Die laufenden Mittelwerte stehen im Checkpoint.
- Code: `probly_rl/agent.py` (`_update_running`, `_scaled_ucb`), `probly_rl/config.py`.

## Aufbau (Vorlauf)

- `ens_ucb_prior` (UCB von Anfang an, Prior 3), also der Fall, in dem UCB bisher geschadet hat.
- Deep Sea 10×10 (10.000 Schritte) und CartPole (20.000 Schritte), je 10 Seeds.
- Nachrechnen im Ordner `deepsea_rl` (etwa 12 Minuten auf 10 Kernen):
  ```sh
  python suite.py --envs deepsea10 cartpole --seeds 0 1 2 3 4 5 6 7 8 9 --out results/suite/vorlauf_t25 --basis ens_ucb_prior \
    --setups ens_ucb_prior "ens_ucb_prior:ucb_scale=sigma,beta=0.02" "ens_ucb_prior:ucb_scale=sigma,beta=0.05" \
    "ens_ucb_prior:ucb_scale=sigma,beta=0.2" "ens_ucb_prior:ucb_scale=gap,beta=0.5" \
    "ens_ucb_prior:ucb_scale=gap,beta=1.0" "ens_ucb_prior:ucb_scale=gap,beta=2.0"
  ```

## Ergebnisse

| Einstellung | Deep Sea 10×10 gelöst | CartPole Return am Ende | IQM (beide normiert) |
|---|---|---|---|
| **ohne Normalisierung, β = 2 (Basis)** | 9/10 | 34.8 | 0.44 [0.21, 0.58] |
| `sigma`, β = 0.02 | 0/10 | 47.3 | 0.00 |
| `sigma`, β = 0.05 | 5/10 | 80.2 | 0.14 |
| `sigma`, β = 0.2 | **10/10** | 30.5 | **0.53** [0.48, 0.58] |
| `gap`, β = 0.5 | 1/10 | **146.2** | 0.08 |
| `gap`, β = 1 | 3/10 | 98.8 | 0.10 |
| `gap`, β = 2 | 7/10 | 113.6 | 0.39 |
| zum Vergleich: DQN (Testreihe, 5 Seeds) | | 180.1 | |
| zum Vergleich: ε → UCB + Prior ohne Normalisierung (Testreihe, 5 Seeds) | | 160.3 | |

## Was man daraus ablesen kann

- **Kein gemeinsames β.** Je stärker der Bonus, desto besser Deep Sea und desto schlechter CartPole. Das
  gilt für beide Formen; die Normalisierung verschiebt nur, wo auf dieser Linie man landet.
- **`gap` hilft CartPole am meisten** (146 statt 35), löst Deep Sea dann aber kaum noch. `sigma` mit
  β = 0.2 ist die beste Einstellung für Deep Sea, auf CartPole aber so schlecht wie ohne Normalisierung.
- **Der Schaden auf CartPole kommt nicht nur von zu viel Bonus.** Auch mit sehr kleinem Bonus (`sigma`,
  β = 0.02, fast gierig) bleibt CartPole bei 47. Ohne ε-Phase fehlt dort offenbar die zufällige
  Erkundung am Anfang; der Bonus allein ersetzt sie nicht.
- **Die ε-Phase löst das Problem bereits:** ε → UCB + Prior ohne Normalisierung erreicht auf CartPole
  160 und schadet in der Testreihe nirgends.

## Entscheidung

T25 als negatives Ergebnis abschließen. Die Einstellung bleibt im Code (Standard aus). Die volle
Testreihe wird nicht gerechnet, weil schon der Vorlauf zeigt, dass sich die Zielkonflikte nicht auflösen.
Falls doch gewünscht: `gap`, β = 2 zusammen mit der ε-Phase wäre der aussichtsreichste Kandidat
(`ens_switch_prior:ucb_scale=gap,beta=2.0`).

## Für die Arbeit

„Ein β für alle Umgebungen“ lässt sich durch Normieren von σ nicht erreichen: Deep Sea braucht viel
gezielte Erkundung, CartPole wenig, und kein Maßstab für σ macht beides zugleich richtig. Robust über die
Testreihe ist bisher nur die Mischung aus einer kurzen ε-Phase und UCB.
