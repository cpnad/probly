# Versuch 2026-12-03: Bausteine zusammen (T31)

**Kurz:** Dueling, Prioritized Replay und Thompson + UCB helfen einzeln. Zusammen helfen sie nicht
mehr: IQM 0.42 gegen 0.43 der Basis, Deep Sea 6/10 statt 8/10. **Erst mit εz-greedy dazu wird es die
beste Einstellung bisher: IQM 0.60 [0.52, 0.66]** gegen 0.43 [0.33, 0.52]. Damit berühren sich die
Intervalle nur noch. Auf MountainCar kommen 9 von 10 Seeds nach oben (p = 0.004), auf Acrobot
scheitert keiner, CartPole erreicht 241 statt 186. Der Preis ist wieder LunarLander (−22.8 statt −2.5,
nicht gesichert). Mit zusätzlich 10 % ε-Phase löst die Einstellung Deep Sea 15×15 in 10 von 10 Seeds
und liegt auf LunarLander vorn (13.0). Dafür kommen auf MountainCar nur 4 Seeds nach oben, IQM 0.58.

Gehört zu: Todo T31 in [`TODO.md`](../../TODO.md). Anlass: [Bestätigung](2026-12-03_bestaetigung.md)
zeigt zwei Gruppen von Bausteinen, die sich ergänzen könnten.

## Aufbau

- Basis `ens_switch_prior` wie in T30.
- Drei Einstellungen, jede mit Dueling, Prioritized Replay (α = 0.6, σ in der Priorität) und Thompson + UCB
  nach der ε-Phase (D + P + T):
  1. D + P + T allein
  2. D + P + T + εz-greedy (μ = 2)
  3. D + P + T + εz-greedy + 10-%-ε-Phase
- Testreihe `suite.py`, Seeds 0 bis 9 überall.
- Nachrechnen im Ordner `deepsea_rl` (80 Minuten auf 10 Kernen, 180 Läufe), Teil B von `run_nacht.sh`:
  ```sh
  python suite.py --name summary_zusammen --basis ens_switch_prior --seeds 0 1 2 3 4 5 6 7 8 9 \
    --setups ens_switch_prior \
    "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb" \
    "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0" \
    "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,switch_frac=0.1,eps_decay_frac=0.1"
  ```
  Bericht: `results/suite/short/summary_zusammen.txt` (und `.json`).

## Ergebnisse

### Gesamtwert

| Einstellung | IQM Ende | 95-%-Intervall | IQM Kurve | schadet | gesichert besser |
|---|---|---|---|---|---|
| **Basis ε → UCB + Prior** | 0.43 | [0.33, 0.52] | 0.36 | | |
| D + P + T | 0.42 | [0.33, 0.50] | 0.30 | nirgends (Verdacht: Deep Sea, Glukose) | – |
| **D + P + T + εz-greedy** | **0.60** | [0.52, 0.66] | **0.39** | nirgends | MountainCar (p = 0.004) |
| D + P + T + εz-greedy + 10 % ε-Phase | 0.58 | [0.49, 0.66] | 0.38 | nirgends | – |
| *zum Vergleich aus T30: + Dueling allein* | 0.56 | [0.49, 0.62] | 0.32 | nirgends | Glukose |
| *zum Vergleich aus T30: + εz-greedy allein* | 0.53 | [0.46, 0.59] | 0.34 | nirgends | MountainCar, Glukose |

### Je Umgebung (Return ohne Zufall am Ende, 10 Seeds)

| Einstellung | Deep Sea 15 gelöst | MountainCar (Seeds oben) | Acrobot (gescheitert) | CartPole | LunarLander | Glukose (schlechtester Seed) |
|---|---|---|---|---|---|---|
| **Basis** | 8/10 | −189.9 (3) | −155.0 (1) | 186.0 | −2.5 | 439.5 (405) |
| D + P + T | 6/10 | −193.0 (2) | −168.5 (0) | 179.0 | −2.1 | 423.7 (**235**) |
| **D + P + T + εz** | 8/10 | **−153.4 (9)** | −105.2 (0) | **241.4** | −22.8 | 445.5 (374) |
| D + P + T + εz + 10 % | **10/10** | −179.6 (4) | −126.0 (1) | 165.5 | **13.0** | 444.0 (382) |

Alle drei Einstellungen kosten etwa gleich viel Rechenzeit wie die Basis (260 s je Lauf im Mittel).

## Was man daraus ablesen kann

- **Die Bausteine addieren sich nicht einfach.** Dueling und Thompson + UCB lösen Deep Sea einzeln
  in 10/10, zusammen mit Prioritized Replay nur in 6/10. Prioritized Replay mit σ in der Priorität
  spielt immer wieder Übergänge ab, bei denen die Mitglieder uneins sind. Mit Thompson + UCB folgt
  dazu jede Episode nur einem Mitglied. Vermutlich gleichen sich die Mitglieder dadurch schneller an,
  und die Erkundung auf Deep Sea endet früher. Belegt ist das nicht. Auf Glukose fällt ein Seed auf
  235, ein Ausreißer wie bei Prioritized Replay allein (dort 0.02 ± 0.73).
- **εz-greedy macht aus D + P + T die beste Einstellung.** Mit längeren Zufallsfolgen in der ε-Phase
  sammelt der Replay-Speicher vielfältigere Übergänge. Davon profitieren Prioritized Replay und
  Dueling. MountainCar (9/10 oben) und CartPole (241) sind so gut wie bei keiner Einstellung zuvor.
- **Eine kürzere ε-Phase verschiebt den Schwerpunkt.** Mit 10 % geht mehr Budget an Thompson + UCB.
  Deep Sea wird in allen Seeds gelöst und LunarLander ist am besten. Dafür ist die Zeit für εz-greedy
  kürzer, und MountainCar fällt zurück. Wieder derselbe Zielkonflikt zwischen dünner und dichter
  Belohnung.
- **Gegen die Basis gesichert ist nur MountainCar.** Über alle Umgebungen zusammen berühren sich die
  Intervalle (0.52 gegen 0.52). Mit 10 Seeds ist das der deutlichste Abstand bisher, aber noch kein
  gesicherter.

## Nachtrag: IQM-Differenz zur Basis

Mit der IQM-Differenz zur Basis (95-%-Bootstrap-Intervall, siehe [Bestätigung](2026-12-03_bestaetigung.md)):
D + P + T −0.01 [−0.14, +0.11]; **D + P + T + εz +0.16 [+0.04, +0.29]**; D + P + T + εz + 10 % ε-Phase
+0.15 [+0.02, +0.28]. Die beiden Einstellungen mit εz-greedy sind damit über alle Umgebungen zusammen
gesichert besser als die Basis. Mit 20 Seeds bestätigt in [20 Seeds](2026-12-03_20seeds.md).

## Nächste Schritte

| Frage | Versuch |
|---|---|
| Hält D + P + T + εz auch mit mehr Seeds? | Seeds 10 bis 19 überall, dazu die Basis |
| Ist Prioritized Replay der Störenfried bei Deep Sea? | D + T + εz ohne Prioritized Replay |
| Wie viel trägt probly noch? | dieselben Bausteine auf DQN (Dueling + Prioritized Replay + εz-greedy ohne σ) |

## Für die Arbeit

ε → UCB + Prior lässt sich zu einer Art „Rainbow mit probly“ ausbauen. Mit Dueling, Prioritized Replay,
Thompson + UCB und εz-greedy steigt der Gesamtwert von 0.43 auf 0.60, und keine Umgebung wird
gesichert schlechter. Die Bausteine wirken aber nicht unabhängig voneinander. Ohne εz-greedy heben
sie sich gegenseitig auf.
