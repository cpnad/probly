# Versuch 2026-12-03: UCB/probly kombiniert mit anderen RL-Verfahren

**Kurz:** Acht Kombinationen von ε → UCB + Prior mit bekannten DQN-Bausteinen und zwei reine
DQN-Bausteine liefen auf der Testreihe. **Sechs von acht Kombinationen schaden nirgends.** Vorn liegen
Dueling (IQM 0.52), εz-greedy und Thompson + UCB nach der ε-Phase (beide 0.48) sowie Prioritized Replay
mit σ in der Priorität (0.46). Die Basis hat 0.39, die Intervalle überlappen aber. **Das pessimistische
Target (α = 0.5) schadet** auf Acrobot und LunarLander. **IDS ohne ε-Phase schadet** auf vier Umgebungen.
NoisyNets bringen DQN nichts. εz-greedy hilft DQN auf MountainCar gesichert, von −200 auf −148.

Gehört zu: Todo T29 in [`TODO.md`](../../TODO.md), Ideen I41 bis I46 in [`IDEEN.md`](../../IDEEN.md).
Der zweite Teil von T29, probly mit PPO und SAC aus stable-baselines3, steht in einem eigenen Protokoll.

## Was eingebaut wurde

Alle Einstellungen sind in `AgentConfig` standardmäßig aus. Die Standardläufe bleiben bitgleich
(geprüft mit dqn, ens_switch_prior, ens_ucb_prior und boot_prior auf Deep Sea 10×10, Seed 0).

| Einstellung | Was sie tut | Herkunft |
|---|---|---|
| `target_pessimism=α` | Lernziel mit Q̄(s′) − α·σ(s′): optimistisch handeln, pessimistisch lernen | Maxmin-DQN, REDQ, OAC (I41) |
| `eps_repeat_mu=μ` | in der ε-Phase eine Zufallsaktion für n ~ Zipf(μ) Schritte wiederholen | εz-greedy, Dabney et al. 2021 (I42) |
| `directed="ids"` | Aktion mit dem kleinsten Bedauern²/Informationsgewinn statt UCB, λ = 0.1 | Information-Directed Sampling, Nikolov et al. 2019 (I43) |
| `directed="thompson_ucb"` | pro Episode einem Mitglied folgen und den UCB-Bonus β·σ addieren | Mischung aus Bootstrapped DQN und UCB (I46) |
| `dueling=True` | Netz mit Zustandswert und Vorteil je Aktion, Q = V + A − mean(A) | Wang et al. 2016 (I44) |
| `per_alpha=0.6` | Prioritized Replay, Priorität = TD-Fehler + σ, Gewichte β von 0.4 auf 1 | Schaul et al. 2016, σ-Teil neu (I44) |
| `noisy=True` | NoisyNets mit faktorisiertem Rauschen statt ε (nur mit DQN gemessen) | Fortunato et al. 2018 (I44) |

IDS und Thompson + UCB liegen als neue flexdispatch-Decider in `probly_contrib/decider_action/` vor
(`action_from_ids`, `action_from_thompson_ucb`), jeweils mit einem Backend für numpy und einem für torch.

## Aufbau

- Basis: `ens_switch_prior`, also Ensemble K = 5, Prior 3, 30 % ε-Phase, danach UCB mit β = 2. Die
  DQN-Bausteine εz-greedy und NoisyNets werden zusätzlich gegen `dqn` verglichen.
- „von Anfang an“ heißt `ens_ucb_prior`, also ohne ε-Phase.
- Testreihe `suite.py`, Seeds wie in T28: Glukose und LunarLander 10, die übrigen Umgebungen 5. Die
  Basisläufe stammen aus der Ausgangslage.
- Nachrechnen im Ordner `deepsea_rl` (2 h 45 min auf 10 Kernen, 400 neue Läufe):
  ```sh
  sh run_kombinationen.sh
  ```
  Berichte: `results/suite/short/summary_kombinationen.txt` (gegen ens_switch_prior) und
  `summary_kombinationen_dqn.txt` (gegen dqn), jeweils mit `.json`.

## Ergebnisse

### Gesamtwert und „schadet nirgends“

| Einstellung | IQM Ende | 95-%-Intervall | IQM Kurve | schadet gegen die Basis | gesichert besser |
|---|---|---|---|---|---|
| **Basis ε → UCB + Prior** | 0.39 | [0.30, 0.46] | 0.34 | | |
| + Dueling | **0.52** | [0.45, 0.58] | 0.30 | nirgends | Glukose (p = 0.003) |
| + εz-greedy (μ = 2) | 0.48 | [0.41, 0.52] | 0.33 | nirgends | Glukose (p = 0.027) |
| Thompson + UCB nach der ε-Phase | 0.48 | [0.42, 0.53] | **0.36** | nirgends | Glukose (p = 0.027) |
| + Prioritized Replay (σ in der Priorität) | 0.46 | [0.37, 0.54] | 0.35 | nirgends (Verdacht: Deep Sea) | – |
| IDS nach der ε-Phase | 0.42 | [0.32, 0.50] | 0.30 | nirgends (Verdacht: Deep Sea) | – |
| Thompson + UCB von Anfang an | 0.42 | [0.30, 0.52] | 0.30 | nirgends (Verdacht: Glukose) | – |
| + pessimistisches Target (α = 0.5) | 0.24 | [0.16, 0.33] | 0.21 | **Acrobot (p = 0.013), LunarLander (p = 0.001)** | – |
| IDS von Anfang an | 0.17 | [0.09, 0.30] | 0.10 | **Deep Sea, Acrobot, CartPole, LunarLander** | – |
| *DQN* | 0.28 | [0.19, 0.41] | 0.25 | | |
| *DQN + εz-greedy* | 0.46 | [0.38, 0.53] | 0.32 | **LunarLander (−0.11, p = 0.027)** | MountainCar (p = 0.004) |
| *DQN + NoisyNets statt ε* | 0.27 | [0.18, 0.41] | 0.20 | nirgends | – |

„schadet“ heißt: normiert mehr als 0.1 unter der Basis und Mann-Whitney einseitig p < 0.05.

### Je Umgebung (Return ohne Zufall am Ende, Mittel über die Seeds)

| Einstellung | Deep Sea 15 gelöst | MountainCar (Seeds oben) | Acrobot (Seeds gescheitert) | CartPole | LunarLander | Glukose | Zeit je Lauf |
|---|---|---|---|---|---|---|---|
| **Basis** | 4/5 | −188.7 (1) | −171.3 (1) | 160.3 | −2.5 | 439.5 | 254 s |
| + Dueling | **5/5** | −187.2 (1) | −169.6 (1) | 198.4 | −10.0 | **459.4** | 336 s |
| + εz-greedy | 4/5 | −173.7 (3) | −94.1 (0) | 178.1 | −31.7 | 455.1 | 242 s |
| Thompson + UCB nach ε | **5/5** | −192.7 (2) | −190.7 (1) | 174.2 | −0.1 | 455.1 | 281 s |
| + Prioritized Replay | 3/5 | −168.1 (3) | **−84.1** (0) | 179.1 | −0.1 | 438.3 | 314 s |
| IDS nach ε | 2/5 | −185.0 (1) | −115.7 (0) | 157.3 | −6.2 | 446.9 | 265 s |
| Thompson + UCB von Anfang an | 4/5 | −175.1 (4) | −170.5 (1) | 157.4 | −20.1 | 407.4 | 262 s |
| + pessimistisches Target | **5/5** | −200.0 (0) | −500.0 (5) | **272.9** | −124.8 | 433.3 | 238 s |
| IDS von Anfang an | 0/5 | −159.4 (3) | −322.9 (2) | 74.1 | −69.7 | 399.4 | 271 s |
| *DQN* | 1/5 | −200.0 (0) | −338.6 (3) | 180.1 | 7.4 | 435.0 | 144 s |
| *DQN + εz-greedy* | 2/5 | **−148.3 (5)** | −240.7 (1) | 203.5 | −35.0 | 449.1 | 152 s |
| *DQN + NoisyNets* | 1/5 | −200.0 (0) | −340.5 (3) | 173.3 | −11.3 | 427.2 | 162 s |

## Was man daraus ablesen kann

- **Der probly-Teil verträgt sich mit den üblichen Bausteinen.** Dueling, Prioritized Replay, εz-greedy,
  IDS und Thompson + UCB lassen sich auf ε → UCB + Prior setzen, ohne dass es irgendwo gesichert
  schlechter wird. Alle liegen im Gesamtwert über der Basis, aber innerhalb ihres Intervalls.
- **Mehr gezielte Erkundung hilft bei dünner Belohnung und kostet bei dichter.** εz-greedy und
  Prioritized Replay lösen Acrobot in jedem Seed und kommen auf MountainCar öfter nach oben. εz-greedy
  verliert dafür auf LunarLander (−0.07 bei ens_switch_prior, −0.11 und gesichert bei DQN). Es ist
  derselbe Zielkonflikt wie bei β normalisieren und bei der Länge der ε-Phase.
- **σ in der Priorität ist die beste reine Ergänzung.** Prioritized Replay verliert nirgends mehr als
  0.03, außer auf Deep Sea mit 3 statt 4 gelösten Seeds (p = 0.30). Es kostet etwa 25 % mehr Rechenzeit.
- **Thompson + UCB nach der ε-Phase ist am gleichmäßigsten.** Es löst Deep Sea in allen Seeds, hat die
  höchste Kurve (IQM 0.36) und ist nirgends unter der Basis. Ohne ε-Phase wird es auf LunarLander
  und Glukose schlechter, wie UCB.
- **Ohne ε-Phase scheitert IDS.** IDS von Anfang an verliert auf vier Umgebungen gesichert und findet
  Deep Sea nie. Nach der ε-Phase ist IDS etwa so gut wie UCB. Das bestätigt noch einmal, dass die ε-Phase
  der robuste Baustein ist.
- **Pessimismus im Target ist bei α = 0.5 zu stark.** Er hilft auf CartPole, wo Überschätzung bremst
  (273 statt 160, p = 0.11), und Deep Sea löst sich in allen Seeds. Acrobot kommt aber in keinem Seed
  ins Ziel, und LunarLander bricht ein. Der Abzug −α·σ macht Zustände, die noch kaum gesehen wurden,
  unattraktiv. Damit hebt er den Optimismus der Aktionswahl wieder auf.
- **NoisyNets ersetzen ε nicht.** Mit NoisyNets statt ε liegt DQN überall auf gleicher Höhe oder
  darunter. Das Rauschen in den Gewichten lernt ohne Prior zu schnell weg.
- **Vorsicht bei Glukose.** Alle drei gesichert besseren Ergebnisse liegen auf Glukose. Die Basis hat dort
  einen eher niedrigen Wert gezogen: 0.05 ± 0.40, mit 10 % ε-Phase waren es 443.1 statt 439.5. Bei
  10 Einstellungen × 6 Umgebungen sind auch 2 bis 3 Zufallstreffer bei p < 0.05 zu erwarten. Gesichert
  besser sollte man hier erst nach einer Bestätigung schreiben.

## Nächste Schritte

| Frage | Versuch |
|---|---|
| Halten die Vorsprünge? | Dueling, εz-greedy, Thompson + UCB, Prioritized Replay mit 10 Seeds überall |
| Addieren sich die Bausteine? | ε → UCB + Prior mit Dueling + Prioritized Replay + Thompson + UCB, mit und ohne εz-greedy |
| Pessimismus schwächer? | `target_pessimism` 0.1 und 0.2, besonders auf CartPole |
| εz-greedy ohne Kosten bei dichter Belohnung? | kleineres μ (z. B. 1.5) oder nur in der ersten Hälfte der ε-Phase |
| IDS mit anderem λ? | λ 0.03 und 0.3 nach der ε-Phase |

## Für die Arbeit

Die Unsicherheit aus probly lässt sich mit den üblichen DQN-Erweiterungen kombinieren, ohne dass die
Robustheit leidet: Dueling, Prioritized Replay, εz-greedy, IDS und Thompson + UCB schaden auf keiner
der sechs Umgebungen. σ hat dabei zwei neue Aufgaben, in der Priorität des Replay-Speichers und im
Informationsgewinn von IDS. Schaden richtet nur an, wer die ε-Phase weglässt oder σ im Lernziel
abzieht.
