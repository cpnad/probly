# Versuch 2026-12-02: Wie viel tragen UCB und die ε-Phase bei?

**Kurz:** Mit 30 Seeds ist ε → UCB + Prior auf Deep Sea 10×10 die einzige Variante, die alle Seeds löst
(30/30). Reines UCB und reines ε-greedy, beide mit Prior, kommen auf je 26/30 (p = 0.11). Auf 15×15
liegen alle drei gleichauf (22, 22, 20 von 30). UCB macht dort das Finden schneller, nicht häufiger.
Bootstrapped DQN + Prior ist auf 10×10 signifikant schlechter (22/30, p = 0.005).

Gehört zu: Todo T4 in [`TODO.md`](../../TODO.md), Idee I3 in [`IDEEN.md`](../../IDEEN.md). Anlass war der
Nebenbefund aus [Blick in die Zukunft](2026-12-02_blick_in_die_zukunft.md): ε-greedy + Prior kam mit
10 Seeds fast an unser Verfahren heran.

## Frage

1. Braucht es mit Prior die ε-Phase vor UCB noch (`ens_ucb_prior` gegen `ens_switch_prior`)?
2. Wie viel trägt UCB bei, wie viel der Prior (`ens_eps_prior` gegen `ens_switch_prior`)?

## Aufbau

- Varianten, alle Ensemble K = 5 mit Prior 3:
  - `ens_switch_prior`: 30 % ε-greedy, dann UCB (β = 2), unser Verfahren
  - `ens_ucb_prior`: UCB von Anfang an
  - `ens_eps_prior`: nur ε-greedy auf Q̄
  - `boot_prior`: Bootstrapped DQN + Prior (Vergleichsbasis)
- Deep Sea 10×10 mit 10.000 und 15×15 mit 30.000 Schritten, Seeds 0 bis 29.
- `ens_switch_prior` und `boot_prior` lagen schon vor (`results/agents/deepsea10`, `deepsea15`).
- Nachrechnen im Ordner `deepsea_rl`:
  ```sh
  python benchmark.py --envs deepsea10 --variants ens_ucb_prior ens_eps_prior --seeds $(seq 0 29) --steps 10000 --out results/agents/deepsea10
  python benchmark.py --envs deepsea15 --variants ens_ucb_prior ens_eps_prior --seeds $(seq 0 29) --steps 30000 --out results/agents/deepsea15
  ```

## Ergebnisse

| Variante | 10×10 gelöst | gelöst ab | erstes Ziel | p | 15×15 gelöst | gelöst ab | erstes Ziel | p |
|---|---|---|---|---|---|---|---|---|
| **ε → UCB + Prior** | **30/30** | 4.000 | 2.295 | | **22/30** | 15.000 | 10.665 | |
| UCB + Prior | 26/30 | 7.000 | 4.715 | 0.11 | 22/30 | 15.000 | 10.928 | 1.00 |
| ε-greedy + Prior | 26/30 | 4.000 | 2.165 | 0.11 | 20/30 | 18.000 | 15.105 | 0.78 |
| Bootstrapped DQN + Prior | 22/30 | 6.000 | 4.815 | 0.005 | 18/30 | 15.000 | 12.885 | 0.41 |

„gelöst ab“ und „erstes Ziel“: Median in Schritten. p: Fisher-Test gegen ε → UCB + Prior, zweiseitig.

## Was man daraus ablesen kann

- **Die Mischung ist auf 10×10 am besten, aber nur knapp.** Nur ε → UCB löst alle 30 Seeds. Gegen die
  beiden reinen Formen ist das mit p = 0.11 nicht signifikant; gegen Bootstrapped DQN + Prior schon.
- **Die ε-Phase hilft UCB beim Start.** Reines UCB findet das Ziel auf 10×10 erst nach 4.715 Schritten
  (Median), mit ε-Phase nach 2.295. Auf 15×15 ist der Unterschied weg.
- **UCB beschleunigt auf 15×15 das Finden.** ε-greedy + Prior findet das Ziel im Median erst nach 15.105
  Schritten, mit UCB nach rund 10.700. Am Ende sind aber fast gleich viele Seeds gelöst.
- **Der Prior trägt den Großteil.** Ohne Prior löste ε → UCB auf 15×15 nur 7/30 (Vergleich 1 auf der
  Ergebnisseite). Mit Prior kommt sogar reines ε-greedy auf 20/30. UCB fügt dazu Tempo hinzu, aber auf
  15×15 keine messbar höhere Erfolgsquote.
- **Aussagekraft:** Für einen Unterschied von 2 bis 4 Seeds von 30 reicht die Zahl der Seeds nicht (siehe
  T5: auf 15×15 wären etwa 200 bis 250 nötig).

## Für die Arbeit

Ehrlicher Satz für die Vorstellung: „Den größten Schritt macht der Prior. UCB auf der probly-Unsicherheit
macht das Finden schneller und ist zusammen mit einer kurzen ε-Phase die einzige Variante, die 10×10 in
allen 30 Seeds löst. Einen signifikanten Vorsprung von UCB gegenüber ε-greedy, beide mit Prior, zeigen
30 Seeds nicht.“

## Nächste Schritte

- Für den Vortrag „Schritte bis gelöst“ als Kurve zeigen (Anteil gelöster Seeds über die Schritte),
  dort ist der Tempo-Unterschied sichtbar: `plot_deepsea.py`.
- Auf der Testreihe (T24) prüfen, ob UCB außerhalb von Deep Sea schadet oder hilft.
