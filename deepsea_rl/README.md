# deepsea_rl

Teilprojekt **Deep Sea** im Team-Fork von probly, Branch `deepsea`.

## Ziel dieses Branches

1. **Zeigen, dass probly-Unsicherheit Exploration in RL gezielt lenken kann.** Ein DQN mit einem
   probly-Ensemble misst, wo es wenig weiß (σ), und erkundet mit UCB (Q̄ + β·σ) genau dort. Testfeld
   ist Deep Sea aus bsuite: Das Ziel liegt am Ende eines langen Wegs, den Zufallsexploration kaum findet.
2. **Daraus Bausteine für alle Teilprojekte machen.** `probly_rl/` ist ein Blueprint: ein DQN-Agent,
   in den man Umgebung, Netz, probly-Methode und Explorationsregel einsetzt. Das ist die Antwort auf
   die Frage aus dem Team-Meeting, wie RL und probly allgemein verbunden werden (Vorstellung am 21.12.).
3. **Beiträge an probly vorbereiten.** Regeln zur Aktionswahl für `probly.decider`
   (`probly_contrib/`) und ein Issue zu einem gefundenen Fehler (`docs/probly_beitrag/`).

## Stand in Zahlen

Deep Sea, 30 Seeds, gelöst = Ziel ohne Zufall erreicht:

| Variante | 10×10 | 15×15 |
|---|---|---|
| DQN, ε-greedy | 6/30 | 1/30 |
| MC-Dropout, ε → UCB | 8/30 | – |
| Bootstrapped DQN + Prior | 22/30 | 18/30 |
| **Ensemble, ε → UCB + Prior** | **30/30** | **22/30** |

Der Vorsprung bleibt auch bei gleicher Rechenzeit. Auf 15×15 ist der Abstand zu Bootstrapped DQN +
Prior mit 30 Seeds nicht signifikant (dafür bräuchte es etwa 200 Seeds pro Variante).

Größere Gitter mit langem Budget (T12, T48, T51): DQN löst 20×20 und 25×25 in keinem Seed, auch nicht
mit 500.000 Schritten. Der Standard löst 17/20 und 30/40, die Basis 18/20 und 24/40. Auf der Testreihe
aus sechs Umgebungen ist der Standard über 60 Seeds gesichert besser als die Basis (+0.11 [+0.06, +0.17],
T53).

Gleiches Tuning für alle drei ändert den Abstand nicht (T16). Gegen starke Verfahren ohne probly (T54,
stable-baselines3 mit den Einstellungen aus dem rl-baselines3-zoo): Mit denselben Einstellungen verbessert der
Standard DQN auf drei von vier Umgebungen, gesichert mit dem passenden Budget (+0.14 [+0.08, +0.23]); auf
LunarLander ist er schlechter. Mit knappem Budget ist er das beste einzelne Verfahren über fünf Umgebungen,
vor PPO und DQN. Den Spezialisten je Umgebung schlägt er nicht: PPO ist auf MountainCar und CartPole besser,
ein einfacher Zählbonus löst Deep Sea genauso oft.

## Wie es weitergeht

- [`docs/probly_rl_anleitung.md`](docs/probly_rl_anleitung.md): **`probly_rl` im eigenen Projekt nutzen**, für die
  anderen Teams: welche Andockstelle passt, Schnellstart, eigene Umgebung, Bonus für PPO/SAC, Sicherheits-Fallback.
- [`docs/zusammenfassung_01_bis_07_12.md`](docs/zusammenfassung_01_bis_07_12.md): was vom 01. bis 07.12.
  passiert ist, alle Versuche mit Ergebnis, offene Todos.
- [`docs/seite/fuer_das_team.html`](docs/seite/fuer_das_team.html): **für den Einstieg ohne RL-Vorwissen.**
  Was gebaut wurde, die wichtigsten Ergebnisse einfach erklärt, offene Fragen an das Team
  ([online](https://claude.ai/artifact/DEffDHoxzaR5vsizN1v8ry)).
- [`docs/seite/branches_vergleich.html`](docs/seite/branches_vergleich.html): die vier RL-Branches im Team
  nebeneinander (deepsea, simglucose, SlideStop, Ball-Catching), was sie ergeben und was sie voneinander
  lernen können ([online](https://claude.ai/artifact/Xv1ATqqgEm8horEHkxTLqe)).
- [`UEBERSICHT.md`](UEBERSICHT.md): **zuerst lesen.** Vorschlag für das Endziel (ein Baukasten mit drei
  Andockstellen für probly in RL) und alle Ideen danach geordnet, zu welchem Baustein sie beitragen.
- [`BACKLOG.md`](BACKLOG.md): Zeitleiste mit Änderungen, Tests und Ergebnissen, dazu die nächsten
  Schritte, die aus den Ergebnissen folgen.
- [`TODO.md`](TODO.md): was als Nächstes zu tun ist, nach Termin geordnet. Jedes Todo nennt die Idee, zu der es gehört.
- [`IDEEN.md`](IDEEN.md): alle Ideen nach Thema. Jede Idee nennt ihre Todos oder „noch kein Todo“.
- [`docs/versuche/`](docs/versuche/README.md): ein Protokoll je Versuch, mit Ergebnissen und wie man sie nachrechnet.

## Mehr zum Lesen

Die Idee ist in [`docs/UCB_Erklaerung.md`](docs/UCB_Erklaerung.md) erklärt.
Die Ergebnisseite mit allen Diagrammen liegt in [`docs/seite/index.html`](docs/seite/index.html) (lokal im Browser öffnen),
Hintergrundwissen und mögliche Fragen in [`docs/Wissen_und_Fragen.md`](docs/Wissen_und_Fragen.md).

## Setup

Python 3.12. Alle Befehle im Ordner `deepsea_rl` ausführen:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-nodeps.txt
pytest
```

Die Umgebung liegt in `deepsea_rl/.venv` und nicht in `../.venv`. `../.venv` gehört uv und probly:
Ein `uv run` im Hauptordner (am 03.12. `uv run prek run --all-files`) hat sie mit Python 3.13 neu
angelegt, gymnasium, bsuite und simglucose waren danach weg.

probly kommt aus diesem Fork selbst (`-e ..` in `requirements.txt`, also `../src/probly`).
`requirements-nodeps.txt` installiert simglucose (Glukose-Simulation) und braucht `--no-deps`,
weil simglucose veraltete gym-Versionen verlangt, die es für den Simulator-Kern nicht braucht.
Für die JAXtari-Spiele einmalig `python -m jaxtari.install_sprites` ausführen, siehe [JAXtari nutzen](#jaxtari-nutzen).

### JAXtari nutzen

JAXtari (Paket `JAXtari==0.2.0`, schon in `requirements.txt`) sind Atari-Spiele in JAX mit objektbasierten
Beobachtungen: Positionen und Größen der Objekte statt Pixel. `envs.JaxtariEnv` macht daraus dieselbe
Schnittstelle wie bei Deep Sea. Der Agent bleibt torch, die JAX-Arrays werden in NumPy umgewandelt;
`probly_rl` braucht also keine JAX-Fassung.

1. **Sprites installieren** (einmalig, interaktiv): `python -m jaxtari.install_sprites`. Das Programm fragt,
   ob man eine Lizenz für die Original-Atari-ROMs besitzt. Diese Frage muss jede und jeder selbst beantworten.
   Ohne Lizenz mit **N** antworten, dann werden Ersatz-Sprites geladen. Für objektbasierte Beobachtungen reicht
   das.
2. **Prüfen:** `python jaxtari_pruefen.py` baut Freeway, Pong und Breakout und misst Tempo, Return einer
   Zufallsstrategie und jeder festen Aktion (`results/jaxtari/pruefung.txt`). Daraus kommen die Bezugswerte
   für `suite.py` (gesetzt am 05.12., siehe unten).
3. **Rechnen:** `caffeinate -i sh run_jaxtari.sh > results/jaxtari_log.txt 2>&1`. Das Skript macht erst
   einen Probelauf und rechnet dann Freeway mit DQN, Basis und Standard, 50.000 Schritte, 10 Seeds.

Namen in `envs.py`: `jaxtari-freeway`, `jaxtari-pong`, `jaxtari-breakout`. Weitere der rund 70 Spiele
(`jaxtari.list_available_games()`) lassen sich dort mit einer Zeile ergänzen.

Einstellungen in `envs.py`:
- 2 Frames gestapelt, 4 Frames je Schritt, Belohnung auf −1, 0, +1 begrenzt.
- Höchstens 2.000 Schritte je Episode.
- Netz mit 2 Schichten à 256, ein Training alle 4 Schritte.

Voreinstellungen von JAXtari:
- Klebrige Aktionen mit Wahrscheinlichkeit 0.25.
- Wer ein Leben verliert, beendet die Episode. Bei Breakout endet also jede Bewertung nach dem ersten Leben.

Prüfung vom 05.12. (Ersatz-Sprites, `results/jaxtari/pruefung.txt`):

| Spiel | Beobachtung | Aktionen | Tempo der Umgebung | Zufall | beste feste Aktion | Bezugswerte in `suite.py` |
|---|---|---|---|---|---|---|
| Freeway | 176 | 3 | 5.600 Schritte/s | 0 | **21** (immer hoch) | 0 / 21 |
| Pong | 52 | 6 | 6.600 Schritte/s | −19.4 | −21 | −21 / 21 |
| Breakout | 1.764 | 4 | 1.900 Schritte/s | 0 (Episode 22 Schritte) | 0.4 | 0 / 30 (grob) |

Freeway passt am besten zu probly: Zufall kommt nie über die Straße, die Belohnung gibt es erst nach einer
ganzen Überquerung. Aber Achtung: „immer hoch“ schafft schon 21 Überquerungen. Ein normierter Wert über 1
heißt also, dass der Agent Autos ausweicht, statt nur zu laufen. Pong und Breakout lernen in 50.000 Schritten
kaum etwas; bei Breakout endet eine Episode mit dem ersten verlorenen Leben (nach etwa 22 Schritten).

Entstanden ist das Projekt in einem eigenen Repo mit probly v0.9.1 als Submodule; die Ergebnisse
unter `results/` stammen von dort.

## Dateien

| Datei | Inhalt |
|---|---|
| `probly_rl/` | Blueprint: `UncertaintyDQN` mit austauschbarer Umgebung, Netz, probly-Methode (Adapter für `ensemble`, `dropout`, `subensemble`) und Explorationsregel |
| `qensemble.py` | alter Importpfad für das Q-Ensemble, liegt jetzt in `probly_rl/adapters/ensemble.py` |
| `envs.py` | eine Schnittstelle für Deep Sea, Gymnasium, JAXtari und simglucose, mit Budgets `smoke`/`short`/`long` |
| `agents.py` | die 10 Varianten der Experimente (DQN, Ensemble ε/UCB/ε→UCB, mit Prior, Bootstrapped DQN, MC-Dropout), gebaut aus `probly_rl` |
| `probly_contrib/decider_action/` | Prototyp für einen Beitrag an probly: Aktionswahl aus einer probly-Stichprobe (`action_from_mean`, `_ucb`, `_lcb`, `_thompson`), NumPy und torch. `agents.py` wählt seine Aktionen damit; die Ergebnisse sind bitgleich zu vorher |
| `benchmark.py` | Vergleich über Umgebungen, Varianten, Seeds und Budgets; JSON pro Lauf, Tabelle, Lernkurven |
| `probly_rl/sb3.py` | probly mit stable-baselines3: Weltmodell-Bonus mit optionalem Sicherheits-Fallback für jeden Algorithmus (`WorldModelBonus`), SAC mit Optimistic Actor-Critic (`OptimisticSAC`), unsere Umgebungen als gymnasium (`to_gym`) |
| `sb3_vergleich.py` | PPO gegen PPO mit Weltmodell-Bonus, SAC gegen Optimistic SAC; JSON pro Lauf, Tabelle |
| `run_t12.sh` | T12: Skalierung auf Deep Sea 10 bis 25 (Standard, Basis, DQN; 20 Seeds, langes Budget) nach `results/skalierung` |
| `run_nacht_0412.sh` | Nacht 03./04.12.: T47 bis T53 (Bausteine auf Deep Sea, DQN mit langem Budget, feste ε-Phase, mehr Seeds), danach Tuning bis 10:30 |
| `tuning.py` | T16: gleiche Zufallssuche für DQN, Basis und Standard auf der Testreihe ohne Glukose, fortsetzbar über Nächte (`--bis HH:MM`), Rangliste mit `--bericht` |
| `plot_skalierung.py` | T12: gelöste Seeds und Schritte bis zur Lösung gegen N, Bericht `results/skalierung/summary_t12.txt` |
| `bonus_oder_ucb.py` | T7: derselbe DQN mit UCB, mit Weltmodell-Bonus auf die Belohnung oder beidem, auf Deep Sea |
| `run_kombinationen.sh` | Kombinationen mit anderen RL-Verfahren auf der Testreihe (T29) |
| `suite.py` | Testreihe über 6 Umgebungen (Deep Sea 15×15, MountainCar, Acrobot, CartPole, LunarLander, Glukose): normierte Returns, Gesamtwert (IQM mit Bootstrap-Intervall, ohne Glukose seit T44), „schadet nirgends“ gegen eine Basis |
| `plot_deepsea.py` | Anteil gelöster Seeds über die Schritte, für Deep-Sea-Ergebnisse aus `benchmark.py` |
| `plot_testreihe.py` | normierter Return je Umgebung der Testreihe, Basis gegen Standard (Abbildung der Ergebnisseite) |
| `deepsea_agents.py`, `compare.py` | ursprünglicher Versuch (Proof of Concept) mit Heatmaps von Besuchen und σ |
| `seed_eval.py` | einfacher DQN auf Deep Sea über viele Seeds |

## Blueprint `probly_rl`

Ein DQN-Agent, bei dem man nur noch die Teile einsetzt, die sich ändern sollen:

```python
import gymnasium as gym
from probly_rl import AgentConfig, UncertaintyDQN

agent = UncertaintyDQN(
    gym.make("MountainCar-v0"),     # jede Gymnasium-Umgebung mit diskreten Aktionen
    uncertainty="ensemble",         # "ensemble", "dropout", "subensemble" oder eigener Adapter
    explore="switch",               # "eps", "ucb", "switch", "thompson" oder Funktion Stichprobe -> Aktion
    net=None,                       # optional: nn.Module oder (obs_dim, n_actions) -> nn.Module
    config=AgentConfig(total_steps=50_000),
)
result = agent.learn()
action = agent.act(obs)             # gierig, ohne Erkundung
```

Der empfohlene Standard der Testreihe (Dueling, Prioritized Replay nur nach TD-Fehler,
Thompson + UCB, εz-greedy; +0.11 [+0.06, +0.17] gegen die Voreinstellung über 60 Seeds, T53) ist eine Zeile. Er rechnet
bitgleich wie die Variante `ens_rainbow`:

```python
agent = UncertaintyDQN(env, config=AgentConfig.standard(total_steps=50_000))
```

`tests/test_probly_rl_standalone.py` prüft `probly_rl` ohne den Rest dieses Ordners (eigene kleine
Umgebung, Lauf aus einem Ordner, der nur `probly_rl` enthält). Die Datei kann beim Umzug mitwandern.

| Was man ändern will | Was man ergänzt |
|---|---|
| Umgebung | nichts, Gymnasium mit diskreten Aktionen geht direkt (diskrete Beobachtungen werden One-Hot) |
| Netz | `net=` |
| Explorationsregel | eine Funktion von probly-Stichprobe zu Aktion, z. B. aus `probly_contrib.decider_action` |
| probly-Methode | ein Adapter (`probly_rl/adapters/base.py`): bauen, Stichprobe, Loss, Gewichte. Beispiel für den kürzesten Fall: `probly_rl/adapters/subensemble.py` |

Außerdem: `agent.learn(steps=...)` trainiert in Teilen weiter, `agent.save(pfad)` und
`UncertaintyDQN.load(pfad, env)` speichern und laden, `device="cuda"`/`"mps"` rechnet auf der GPU,
`seed=None` lässt den globalen Zufallszustand unangetastet.

Hinweise zu den Methoden: MC-Dropout nutzt `mc_samples` (Standard 30) Durchläufe; seine
Unsicherheit schrumpft kaum mit mehr Daten, und Thompson Sampling wird dafür abgelehnt, weil es
keine festen Mitglieder gibt. Das Subensemble rechnet den eingefrorenen Rumpf nur einmal.

`agents.py` baut die Varianten der Experimente daraus. Die Ergebnisse sind bitgleich zum
Stand vor dem Umbau (geprüft auf Deep Sea und CartPole). Ein Entwurf für ein probly-Issue zu
einem dabei gefundenen Fehler liegt in `docs/probly_beitrag/issue_weighted_variance.md`.

## Ergebnisse (Deep Sea, `agents.py`, 30 Seeds)

Gelöst = Return ohne Zufall am Ende über 0.5 (optimal 0.99). Gleiches Budget für alle Varianten.

| Variante | 10×10, 10.000 Schritte | 15×15, 30.000 Schritte |
|---|---|---|
| DQN ε-greedy | 6/30 | 1/30 |
| Ensemble ε-greedy | 21/30 | 5/30 |
| Ensemble UCB | 19/30 | 4/30 |
| Ensemble ε → UCB | 28/30 | 7/30 |
| **Ensemble ε → UCB + Prior** | **30/30** | **22/30** |
| Bootstrapped DQN + Prior | 22/30 | 18/30 |

Fisher-Test (zweiseitig), ε → UCB + Prior gegen Bootstrapped DQN + Prior: 10×10 p ≈ 0.005,
15×15 p ≈ 0.41 (nicht signifikant).

![Anteil gelöster Seeds](results/agents/geloest.png)

Nachrechnen:

```sh
V="dqn ens_eps ens_ucb ens_switch ens_switch_prior boot_prior"
python benchmark.py --envs deepsea10 --variants $V --seeds $(seq 0 29) --steps 10000 --out results/agents/deepsea10
python benchmark.py --envs deepsea15 --variants $V --seeds $(seq 0 29) --steps 30000 --out results/agents/deepsea15
python plot_deepsea.py results/agents/deepsea10 results/agents/deepsea15 --out results/agents/geloest.png
```

Mit gewichteten Bellman-Updates (SUNRISE, `--weighted-backup 10`) liegen die Ergebnisse in
`results/agents/*_weighted`.

### Gleiche Rechenzeit

Das Ensemble mit Prior braucht pro Schritt etwa 6× so lange wie DQN. Deshalb bekommt DQN hier
etwa gleich viel Rechenzeit, mit 6 Updates pro Schritt (`--updates-per-step 6`) oder mit 6× so
vielen Schritten:

| Variante | 10×10 | Zeit | 15×15 | Zeit |
|---|---|---|---|---|
| DQN, normal | 6/30 | 4 s | 1/30 | 18 s |
| DQN, 6 Updates pro Schritt | 5/30 | 25 s | 1/30 | 110 s |
| DQN, 6× so viele Schritte | 14/30 | 31 s | 0/30 | 131 s |
| Bootstrapped DQN + Prior | 22/30 | 25 s | 18/30 | 111 s |
| **Ensemble ε → UCB + Prior** | **30/30** | 25 s | **22/30** | 111 s |

![Anteil gelöster Seeds über die Rechenzeit](results/agents/gleiche_rechenzeit/geloest_zeit.png)

Ergebnisse in `results/agents/gleiche_rechenzeit/`, Diagramm mit `python plot_rechenzeit.py --out …`.

## Glukose-Simulation (simglucose, `adolescent#001`, 20.000 Schritte, 10 Seeds)

Belohnung pro Tag höchstens 480. Ein Tag bricht ab bei Blutzucker unter 70 oder über 350 mg/dl.

| Variante | Return am Ende | schlechtester Seed | abgebrochene Tage im Training |
|---|---|---|---|
| DQN ε-greedy | 435 ± 48 | 301 | 0 von 410 |
| Bootstrapped DQN + Prior | 398 ± 70 | 249 | 12 von 414 |
| Ensemble ε → UCB + Prior | 440 ± 17 | 405 | 0 von 410 |

Im Mittel gleichauf mit DQN, aber am stabilsten über die Seeds. Ergebnisse in `results/agents/glucose_short/`.

## Benutzen

```sh
python benchmark.py --envs deepsea10 cartpole --budget smoke          # schneller Probelauf
python benchmark.py --envs deepsea15 --budget long --seeds 0 1 2 3 4  # Deep Sea 15×15
python benchmark.py --envs lunarlander glucose-adolescent1 --budget short
python compare.py                                                     # Deep-Sea-Heatmaps
```

Umgebungen: `deepsea10/15/20`, `cartpole`, `mountaincar`, `acrobot`, `lunarlander`,
`jaxtari-pong/freeway/breakout`, `glucose-adolescent1`, `glucose-adult1`.

## Tests

```sh
pytest                          # Unit-Tests (ca. 10 s)
pytest -m e2e                   # alle Umgebungen mit Budget "smoke" (einige Minuten)
pytest -m "e2e and learning"    # Lerntests mit Budget "short" (länger)
```
