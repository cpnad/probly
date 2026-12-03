# Versuchsprotokolle

Ein Protokoll je Versuch: Frage, was eingebaut wurde, Aufbau, Ergebnisse, Deutung, nächste Schritte und
wie man es nachrechnet. Neueste oben. Frühere Versuche stehen ausführlich auf der Ergebnisseite
([`../seite/index.html`](../seite/index.html)); hier nur kurz mit Verweis auf die Rohdaten.

| Datum | Versuch | Ergebnis in einem Satz | Rohdaten |
|---|---|---|---|
| 2026-12-03 | [Feineinstellung](2026-12-03_feineinstellung.md): Pessimismus α = 0.1, 0.2; εz-greedy μ = 1.5; IDS λ = 0.03, 0.3 | Pessimismus schadet auch schwach (Acrobot), als negatives Ergebnis abgeschlossen; μ = 1.5 schadet auf LunarLander, μ = 2 bleibt; IDS robust gegen λ, auf Deep Sea schwächer als UCB. | `results/suite/short/summary_fein.txt` |
| 2026-12-03 | [Bausteine zusammen](2026-12-03_bausteine_zusammen.md): Dueling + Prioritized Replay + Thompson + UCB, mit εz-greedy und 10 % ε-Phase | Ohne εz-greedy kein Gewinn (IQM 0.42); mit εz-greedy beste Einstellung bisher, IQM 0.60 [0.52, 0.66] gegen 0.43 [0.33, 0.52], MountainCar 9/10 oben (p = 0.004), schadet nirgends. | `results/suite/short/summary_zusammen.txt` |
| 2026-12-03 | [Bestätigung mit 10 Seeds](2026-12-03_bestaetigung.md): Dueling, εz-greedy, Thompson + UCB, Prioritized Replay, 10 % ε-Phase | Alle fünf schaden nirgends und liegen über der Basis (IQM 0.52 bis 0.56 gegen 0.43, Intervalle überlappen); neu gesichert: εz-greedy und 10 % ε-Phase auf MountainCar. | `results/suite/short/summary_bestaetigung.txt` |
| 2026-12-03 | [probly mit PPO und SAC](2026-12-03_sb3.md): Weltmodell-Bonus (PPO), Optimistic Actor-Critic (SAC) aus stable-baselines3 | Mit 10 Seeds: PPO + Bonus löst Deep Sea 10×10 in 9/10 statt 2/10, OAC findet auf MountainCarContinuous in 8/10 statt 0/10 das Ziel (beide p < 0.01); mehr Critics machen OAC schlechter; MountainCar (PPO) scheitert auch mit starkem Bonus. | `results/sb3/` |
| 2026-12-03 | [Kombinationen](2026-12-03_kombinationen.md): ε → UCB + Prior mit Dueling, Prioritized Replay, εz-greedy, IDS, Thompson + UCB, pessimistischem Target; DQN mit εz-greedy und NoisyNets | Sechs von acht Kombinationen schaden nirgends, vorn Dueling (IQM 0.52), εz-greedy und Thompson + UCB (0.48), Prioritized Replay mit σ (0.46) gegen 0.39; Intervalle überlappen. Pessimistisches Target und IDS ohne ε-Phase schaden. | `results/suite/short/summary_kombinationen*.txt` |
| 2026-12-02 | [Länge der ε-Phase](2026-12-02_laenge_epsilon_phase.md): 10, 20, 30, 50 % des Budgets auf der Testreihe | Keine Länge schadet irgendwo; 10 % hat den höchsten Gesamtwert (IQM 0.47 gegen 0.39) und ist in Acrobot und MountainCar am zuverlässigsten, nicht gesichert. | `results/suite/short/summary_t15.txt` |
| 2026-12-02 | [β normalisieren](2026-12-02_beta_normalisieren.md): σ durch laufenden Mittelwert teilen (`ucb_scale`) | Kein β passt für Deep Sea und CartPole zugleich; die Normalisierung verschiebt nur den Kompromiss. Negatives Ergebnis, die ε-Phase bleibt der robuste Weg. | `results/suite/vorlauf_t25/` |
| 2026-12-02 | [Testreihe, Ausgangslage](2026-12-02_testreihe_ausgangslage.md): 5 Varianten, 6 Umgebungen, 5 Seeds | ε → UCB + Prior insgesamt vorn (IQM 0.39 gegen 0.28) und schadet nirgends; Intervalle überlappen. UCB ohne ε-Phase schadet auf CartPole und LunarLander. Nachgeschärft mit 10 Seeds für Glukose/LunarLander und Test hinter „schadet“ (T28). | `results/suite/short/` |
| 2026-12-02 | [UCB oder Prior?](2026-12-02_ucb_oder_prior.md): ε-Phase und UCB einzeln weglassen, 30 Seeds | Nur ε → UCB + Prior löst 10×10 in 30/30, reine Formen 26/30 (p = 0.11); auf 15×15 alle gleichauf, UCB findet schneller. Der Prior trägt den Großteil. | `results/agents/deepsea10/`, `deepsea15/` |
| 2026-12-02 | [Subensemble](2026-12-02_subensemble.md): ein mitlernender Rumpf, K Köpfe | 7/10 (K = 5) und 8/10 (K = 3) statt 10/10, nicht signifikant; σ fällt in der zweiten Hälfte auf ein Viertel. | `results/agents/deepsea10/`, `results/subensemble/k3/` |
| 2026-12-02 | [Blick in die Zukunft](2026-12-02_blick_in_die_zukunft.md): Unsicherheit ins Target, n-Schritt-Returns, drei Runden | Keine Einstellung besser als ohne; ein großer Bonus schadet, ein kleiner ist neutral. Als negatives Ergebnis abgeschlossen. Nebenbei: ε-greedy + Prior fast so gut wie ε → UCB + Prior. | `results/zukunft/` |
| 2026-12-01 | Unsicherheitsquelle austauschen (Vergleich 3) | MC-Dropout 8/30 und 1/30 auf 10×10, Ensemble + Prior 30/30. | `results/agents/unsicherheit/` |
| vor 12/01 | Glukose-Simulation, erster Test | Im Mittel gleichauf mit DQN, am stabilsten, sicherer als Bootstrapped DQN + Prior. | `results/agents/glucose_short/` |
| vor 12/01 | Gleiche Rechenzeit (Vergleich 2) | DQN mit 6× Rechenzeit holt nicht auf; der Vorsprung kommt von der Exploration. | `results/agents/gleiche_rechenzeit/` |
| vor 12/01 | Gleiche Schritte, mit Prior (Vergleich 1) | ε → UCB + Prior 30/30 und 22/30, Bootstrapped DQN + Prior 22/30 und 18/30. | `results/agents/deepsea10/`, `deepsea15/` |
| vor 12/01 | Gewichtete Bellman-Updates (SUNRISE) | Hilft beiden Verfahren etwas, am Abstand ändert sich nichts. | `results/agents/*_weighted/` |
| vor 12/01 | Proof of Concept | ε → UCB löst 10×10 in 10 von 10 Seeds, 15×15 nur 1 von 10. | `results/poc/` |

Vorlage für ein neues Protokoll: die Abschnitte aus dem neuesten Protokoll übernehmen.
