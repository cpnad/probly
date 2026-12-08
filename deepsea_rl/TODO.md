# Todo

Nach Termin geordnet. Jedes Todo hat eine Nummer (T…) und verweist auf die Idee (I…) in
[`IDEEN.md`](IDEEN.md), zu der es gehört. Befehle im Ordner `deepsea_rl` mit aktiver `.venv` ausführen (Setup im [`README.md`](README.md)).

## Bis zur Vorstellung am 21.12.

- [ ] **T1** Pseudocode-Folie mit dem Endziel-Vorschlag aus [`UEBERSICHT.md`](UEBERSICHT.md): die drei
  Andockstellen (Aktionswahl, Belohnung, Sicherheit), je Teilprojekt ein Beispiel (JaxAtari, Glukose,
  Roboter, Curling, LunarLander). Vorher bei allen fragen: Aktionen diskret oder stufenlos? Welcher
  RL-Algorithmus? Umgebung Gymnasium-kompatibel? Am 21.12. das Endziel gemeinsam festlegen. → I26
  *Stand 03.12.: Entwurf mit sechs Folien (https://claude.ai/artifact/YGVgPLiygZ1bM27or2GQm3, privat, zum Teilen freigeben): Titel, Endziel mit
  echtem `probly_rl`-Code, Belege, Testreihe, Aussagekraft (T5), Fragen an die Teilprojekte. Die Fragen
  sind noch nicht gestellt; die Zeilen für LunarLander, JaxAtari, Roboter und Curling sind Annahmen.*
- [ ] **T2** Mit dem Team klären, ob `probly_rl` einen eigenen Ordner auf oberster Ebene bekommt,
  damit alle Teilprojekte es gleich importieren. → I25
  *Stand 03.12.: Vorschlag in [`docs/ablage_probly_rl.md`](docs/ablage_probly_rl.md): eigenes Paket
  `probly_rl/` oben im Fork. Geprüft: `probly_rl` läuft ohne den Rest von `deepsea_rl`. Entscheidung im Team.
  Vorbereitet: `AgentConfig.standard()` (bitgleich zu `ens_rainbow`) und `tests/test_probly_rl_standalone.py`.*
  *07.12.: Anleitung für die anderen Teams in `docs/probly_rl_anleitung.md`, alle Codebeispiele ausgeführt.
  `probly_rl` ist jetzt ein Paket (`pyproject.toml`, bringt `probly_contrib` mit): `pip install -e "deepsea_rl[sb3]"`
  oder direkt von GitHub, Selbsttest `python -m probly_rl`, dazu `DiscretizeActions` und `predict()` wie bei
  stable-baselines3. Geprüft: aus einem fremden Ordner installiert, Selbsttest läuft.*
- [x] **T3** Adapter „Subensemble mit mitlernendem Rumpf“ bauen (3 Köpfe, ein Backbone, wie im Meeting)
  und auf Deep Sea 10×10 gegen das Ensemble vergleichen. → I19
  *Gemessen 02.12.: 7/10 (K = 5) und 8/10 (K = 3) statt 10/10, nicht signifikant; σ fällt beim
  Subensemble in der zweiten Hälfte auf ein Viertel. Protokoll: `docs/versuche/2026-12-02_subensemble.md`.
  Nächste Versuche dort (größere Köpfe, größerer Prior, 30 Seeds).*
  *Stand 02.12.: eingebaut. Einstellung `train_backbone` (Rumpf lernt mit) und
  Prior je Kopf im Subensemble-Adapter, Variante `sub_switch_prior` (wie `ens_switch_prior`). Messen:*
  ```sh
  python benchmark.py --envs deepsea10 --variants sub_switch_prior --seeds $(seq 0 9) --steps 10000 --out results/agents/deepsea10
  python benchmark.py --envs deepsea10 --variants sub_switch_prior --seeds $(seq 0 9) --steps 10000 --num-members 3 --out results/subensemble/k3
  ```
- [x] **T4** `ens_ucb_prior` auf 30 Seeds: Braucht es die ε-Phase mit Prior überhaupt noch? → I3
  Dazu `ens_eps_prior` auf 30 Seeds: In der zweiten Runde (02.12.) war ε-greedy + Prior ohne UCB mit
  9/10 und 8/10 fast so gut wie ε → UCB + Prior. Wie viel trägt UCB, wie viel der Prior?
  *Gemessen 02.12.: 10×10 ε → UCB 30/30, UCB 26/30, ε-greedy 26/30 (p = 0.11); 15×15 22, 22, 20 von 30.
  Die ε-Phase hilft UCB beim Start, UCB macht das Finden schneller, der Prior trägt den Großteil.
  Protokoll: `docs/versuche/2026-12-02_ucb_oder_prior.md`.*
  ```sh
  python benchmark.py --envs deepsea10 --variants ens_ucb_prior --seeds $(seq 0 29) --steps 10000 --out results/agents/deepsea10
  python benchmark.py --envs deepsea15 --variants ens_ucb_prior --seeds $(seq 0 29) --steps 30000 --out results/agents/deepsea15
  python benchmark.py --envs deepsea10 --variants ens_eps_prior --seeds $(seq 0 29) --steps 10000 --out results/agents/deepsea10
  python benchmark.py --envs deepsea15 --variants ens_eps_prior --seeds $(seq 0 29) --steps 30000 --out results/agents/deepsea15
  ```
- [ ] **T5** Den Satz zur Aussagekraft auf eine Folie: 30 Seeds reichen auf 15×15 nicht für einen
  signifikanten Unterschied, etwa 200 bis 250 wären nötig. → I1
  *Stand 03.12.: im Folien-Entwurf (T1), Folie „Wie belastbar?“.*
- [ ] **T6** Issue-Entwurf `docs/probly_beitrag/issue_weighted_variance.md` mit den Betreuenden
  besprechen, auf dem aktuellen upstream-`main` nachprüfen, dann einreichen. → I30
- [ ] **T7** Explorations-Bonus auf die Belohnung nicht neu bauen, sondern mit dem Wrapper aus dem
  Branch `simglucose` (`glucose_rl/wrappers.py`) abstimmen, damit es eine gemeinsame Version gibt.
  Der Wrapper ruft glukose-eigene Funktionen auf und muss dafür verallgemeinert werden (Schätzer für
  jede Umgebung, Fallback-Regler als Parameter). Dann auf Deep Sea vergleichen: Unsicherheit in der
  Aktionswahl (UCB) gegen Unsicherheit als Bonus auf die Belohnung. → I16, I35, I37
  *Stand 03.12.: Verallgemeinert und verglichen. `WorldModelBonus` hat jetzt den Fallback mit dem Regler
  als Parameter und einen Bewertungsmodus. Auf Deep Sea wirkt UCB viel stärker als der Bonus (30/30 und
  21/30 gegen DQN + Bonus 11/30 und 5/30, `sh run_t7.sh`). Offen nur noch: mit dem Glukose-Team abstimmen
  (Regler liefert eine Rate statt einer Aktion; Gauß-Ausgabe übernehmen?). Protokoll:
  `docs/versuche/2026-12-03_t7.md`.*

## Baustein 1 verbessern (jetzt dran: T24)

In dieser Reihenfolge. Jede Verbesserung kommt als Einstellung, die standardmäßig aus ist, damit
alte Ergebnisse bitgleich bleiben. Gemessen wird auf der Testreihe (T24), nicht nur auf Deep Sea.

- [x] **T22** Weg 1, Teil 1: Unsicherheit ins Target. Der Bonus κ·σ(s, a) kommt in das Lernziel und
  wandert über die Bellman-Updates in die Zukunft zurück. Neue Einstellungen `target_bonus`,
  `target_bonus_clip`, `target_bonus_decay`. → I13
  *Stand 02.12.: eingebaut. Erster Test (10 Seeds) schlechter als ohne: κ = 1 löst 9/10 und 6/10
  statt 10/10 und 8/10, κ = 2 nur 2/10 auf 15×15. Nächste Versuche: κ schneller auf 0
  (`--target-bonus-decay 0.5`), Bonus ohne UCB (ε-greedy), um doppelten Optimismus zu vermeiden. Protokoll: `docs/versuche/2026-12-02_blick_in_die_zukunft.md`.*
  *Zweite Runde 02.12.: Abklingen 0.5 hilft nicht (8/10, 3/10); ohne UCB schadet der Bonus am meisten
  (`ens_eps_prior`: 8/10 → 2/10 auf 15×15, p = 0.023). Neue Vermutung: Bonus zu groß gegen die
  Zielbelohnung 1. Dritte Runde mit `--target-bonus 0.1 --target-bonus-clip 0.1`: neutral (10/10 und
  7/10), kein Nutzen. **Abgeschlossen als negatives Ergebnis**; die Einstellung bleibt für die Testreihe.*
- [x] **T23** Weg 1, Teil 2: n-Schritt-Returns. Neue Einstellung `n_step`, im Puffer ein Abzinsungsfaktor
  je Übergang. → I14
  *Stand 02.12.: eingebaut. n = 3 findet das Ziel schneller (erstes Ziel nach 1.440 statt 2.395
  Schritten), bleibt aber seltener drauf: 5/10 und 2/10. Vermutlich mischen die Returns die späteren
  Explorationsaktionen ein. Nächste Versuche: n = 2, n-Schritt nur in der ε-Phase. Protokoll: `docs/versuche/2026-12-02_blick_in_die_zukunft.md`.*
  *Zweite Runde 02.12.: n = 2 löst 9/10 und 4/10; n = 3 nur in der ε-Phase (neue Einstellung
  `n_step_frac`) 6/10 und 8/10. Kein klarer Gewinn, nichts signifikant besser als die Basis.
  **Abgeschlossen als negatives Ergebnis**; die Einstellung bleibt für die Testreihe.*
- [x] **T24** Testreihe `suite.py`: Deep Sea 15×15, MountainCar, Acrobot, CartPole, LunarLander, Glukose
  (und JAXtari Freeway, falls Sprites da sind), je 5 Seeds, Ergebnisse je Umgebung normiert, Gesamtwert
  (IQM) und eine Zeile „schadet nirgends“. Zuerst die Ausgangslage mit `dqn`, `ens_eps`,
  `ens_switch_prior`, `ens_ucb_prior`, `boot_prior`. → I39
  *Stand 02.12.: `suite.py` gebaut und im Smoke-Lauf über alle 6 Umgebungen geprüft; Ausgangslage noch
  nicht gerechnet (150 Läufe, grob 1 bis 2 Stunden auf 10 Kernen):*
  ```sh
  python suite.py                                    # Ausgangslage, Ergebnisse in results/suite/short/
  python suite.py --setups "ens_switch_prior:beta=1.0" --basis ens_switch_prior   # später: eine Verbesserung prüfen
  ```
  *Ausgangslage gerechnet 02.12. (47 Minuten): ε → UCB + Prior IQM 0.41 [0.26, 0.56], DQN 0.26 [0.16, 0.42];
  „schadet“ schlägt bei Glukose für alle an, das ist Seed-Glück von DQN. Protokoll:
  `docs/versuche/2026-12-02_testreihe_ausgangslage.md`.*
- [x] **T28** Testreihe nachschärfen: Glukose und LunarLander mit 10 Seeds; „schadet“ nur melden, wenn
  ein Test (Mann-Whitney) es stützt oder relativ zur Streuung der Basis; Budget für CartPole und
  LunarLander prüfen. → I39
  *Erledigt 02.12.: `SEEDS_PER_ENV`, „schadet“ nur mit Mann-Whitney (p < 0.05), Budget geprüft und
  gelassen. Ergebnis: ε → UCB + Prior schadet nirgends, IQM 0.39 [0.30, 0.46] gegen DQN 0.28.*
  *Offen: Bei Glukose erreicht die feste Grundrate (untere Referenz) schon 437,6, die gelernten Agenten
  lagen bisher bei 435 bis 440. Normiert liegen sie damit um 0, und „schadet nirgends“ reagiert dort
  schon auf etwa 4 Punkte Return. Bezugswerte bei Bedarf in `REFERENCES` anpassen.*
- [x] **T25** β normalisieren (σ durch den laufenden Mittelwert teilen und begrenzen, wie im
  Glukose-Wrapper), damit dieselbe Einstellung in allen Umgebungen passt. → I15
  *Abgeschlossen 02.12. als negatives Ergebnis: Einstellung `ucb_scale` (`sigma`, `gap`) eingebaut; im
  Vorlauf (Deep Sea 10×10, CartPole, UCB ohne ε-Phase) passt kein β für beide. Die ε-Phase bleibt
  der robuste Weg. Protokoll: `docs/versuche/2026-12-02_beta_normalisieren.md`.*
- [x] **T29** Kombinationen mit anderen RL-Verfahren messen: pessimistisches Target, εz-greedy, IDS,
  Thompson + UCB, Dueling, Prioritized Replay, NoisyNets auf der Testreihe (`sh run_kombinationen.sh`);
  PPO mit Weltmodell-Bonus und SAC mit Optimistic Actor-Critic (`python sb3_vergleich.py`). → I41 bis I46
  *Testreihe gemessen 03.12.: sechs von acht Kombinationen schaden nirgends; vorn Dueling,
  εz-greedy, Thompson + UCB nach der ε-Phase und Prioritized Replay mit σ (IQM 0.46 bis 0.52 gegen
  0.39, Intervalle überlappen). Pessimistisches Target (α = 0.5) und IDS ohne ε-Phase schaden.
  Protokoll: `docs/versuche/2026-12-03_kombinationen.md`. SB3 gemessen 03.12.: PPO + Weltmodell-Bonus
  löst Deep Sea 10×10 in 5/5 statt 1/5, OAC findet auf MountainCarContinuous in 4/5 statt 0/5 das Ziel.
  Protokoll: `docs/versuche/2026-12-03_sb3.md`. Weiter in T30 bis T33.*
- [x] **T30** Bestätigung mit 10 Seeds überall: Dueling, εz-greedy, Thompson + UCB, Prioritized Replay,
  10 % ε-Phase, DQN (`sh run_nacht.sh`, Teil A). → T29, T15
  *Gemessen 03.12.: alle fünf schaden nirgends, IQM 0.52 bis 0.56 gegen 0.43 (Intervalle überlappen);
  gesichert εz-greedy und 10 % ε-Phase auf MountainCar. Protokoll: `docs/versuche/2026-12-03_bestaetigung.md`.*
- [x] **T31** Bausteine zusammen: Dueling + Prioritized Replay + Thompson + UCB, dazu εz-greedy und
  10 % ε-Phase (`run_nacht.sh`, Teil B). → I44, I46
  *Gemessen 03.12.: ohne εz-greedy kein Gewinn; D + P + T + εz-greedy ist die beste Einstellung bisher
  (IQM 0.60 gegen 0.43, schadet nirgends). Protokoll: `docs/versuche/2026-12-03_bausteine_zusammen.md`.*
- [x] **T32** Feineinstellung: pessimistisches Target α = 0.1, 0.2; εz-greedy μ = 1.5; IDS λ = 0.03, 0.3
  (`run_nacht.sh`, Teil C). → I41 bis I43
  *Gemessen 03.12.: Pessimismus schadet auch schwach (negativ, abgeschlossen); μ = 1.5 schlechter als 2;
  IDS robust gegen λ. Protokoll: `docs/versuche/2026-12-03_feineinstellung.md`.*
- [x] **T33** SB3 nachschärfen: Deep Sea und MountainCarContinuous mit 10 Seeds, OAC mit 5 Critics,
  Weltmodell-Bonus mit β 0.5 und 1 ohne Abfall auf MountainCar. → I45
  *Gemessen 03.12.: beide Ergebnisse halten mit 10 Seeds (p < 0.01); 5 Critics schlechter als 2;
  PPO auf MountainCar scheitert auch mit β = 1. Protokoll: `docs/versuche/2026-12-03_sb3.md`.*
- [x] **T34** Ablation der besten Einstellung (ohne Prioritized Replay) und dieselben Bausteine auf DQN
  ohne probly (`sh run_morgen.sh`). → T31
  *Gemessen 03.12.: dieselben Bausteine ohne probly nur IQM 0.31 statt 0.60; ohne Prioritized Replay
  gleicher Gesamtwert. Protokoll: `docs/versuche/2026-12-03_ablation.md`.*
- [x] **T35** Deep Sea 15×15 mit 30 Seeds: Basis, Dueling, Thompson + UCB, beste Einstellung (`run_morgen.sh`).
  *Gemessen 03.12.: Dueling 29/30 gegen 22/30 (p = 0.026). Protokoll: `docs/versuche/2026-12-03_deepsea30.md`.*
- [x] **T36** Beste Einstellung, Basis und DQN mit 20 Seeds überall (`run_morgen.sh`).
  *Gemessen 03.12.: IQM-Differenz +0.11 [+0.03, +0.21] gesichert, schadet nirgends; Glukose-Vorsprung
  war Zufall. Protokoll: `docs/versuche/2026-12-03_20seeds.md`. `suite.py` gibt jetzt die IQM-Differenz aus.*
- [x] **T37** εz-greedy mit μ = 3, allein und in der besten Einstellung, 10 Seeds (`run_morgen.sh`).
  *Gemessen 03.12.: allein μ = 3 besser (LunarLander −9 statt −32), in der Kombination μ = 2.
  Protokoll: `docs/versuche/2026-12-03_mu3.md`.*
- [x] **T38** σ in der Priorität weglassen (`per_sigma=0`); D + T + εz mit 10 % ε-Phase (`sh run_morgen2.sh`). → T34
  *Gemessen 03.12.: ohne σ +0.13 statt +0.16, kein Beitrag von σ belegt; D + T + εz mit 10 % ε-Phase
  +0.16 [+0.04, +0.29] ohne Preis auf LunarLander. Protokoll: `docs/versuche/2026-12-03_runde3.md`.*
- [x] **T39** Zweiter Glukose-Patient (`glucose-adult1`, nicht abgestimmt): Basis, beste Einstellungen, DQN
  *Gemessen 03.12.: alle gleichauf, nichts gesichert; Basis mit bestem schlechtesten Seed (414).
  Protokoll: `docs/versuche/2026-12-03_glucose_adult1.md`.*
- [x] **T40** D + T + εz mit 10 % ε-Phase mit 20 Seeds bestätigen (Basis aus T36, `sh run_t40.sh`). → T38
  *Gemessen 03.12.: +0.09 [−0.00, +0.19], knapp nicht gesichert; schadet nirgends, kein Preis auf
  LunarLander. Protokoll: `docs/versuche/2026-12-03_t40.md`.*
- [x] **T41** D + P + T + εz ohne σ in der Priorität mit 20 Seeds (`sh run_t41.sh`): trägt σ in Prioritized Replay etwas bei? → T38
  *Gemessen 03.12.: nein, mit minus ohne σ +0.00 [−0.07, +0.08]; ohne σ +0.11 [+0.02, +0.20] zur Basis,
  kaum Preis auf LunarLander. Protokoll: `docs/versuche/2026-12-03_t41.md`.*
  (`run_morgen2.sh`).
- [x] **T42** Neuen Standard auf frischen Seeds 20 bis 39 prüfen: Basis, D + P + T + εz, D + P + T + εz
  ohne σ in der Priorität (`sh run_t42.sh`). Die Bausteine wurden auf den Seeds 0 bis 9 ausgewählt. → I50, T36, T41
  *Gemessen 03.12.: Gewinn hält, +0.17 [+0.10, +0.25] mit σ, +0.19 [+0.12, +0.27] ohne σ, schadet nirgends;
  über 40 Seeds ohne σ +0.15 [+0.09, +0.21]. `ens_rainbow` jetzt ohne σ (`per_sigma=0`).
  Protokoll: `docs/versuche/2026-12-03_t42.md`.*
- [x] **T43** D + T + εz (ohne Prioritized Replay) mit 20 Seeds (`sh run_t42.sh`); mit 10 Seeds gleich gut (T34). → I44, I50
  *Gemessen 03.12.: gegen die Basis +0.09 [+0.01, +0.19], gegen den Standard schadet es auf MountainCar
  (10/20 statt 17/20 oben, p = 0.004). Prioritized Replay bleibt. Protokoll: `docs/versuche/2026-12-03_t43.md`.*
- [x] **T44** Glukose in der Testreihe klären: Bezugswerte in `REFERENCES` anpassen oder Glukose nur für
  „schadet“ nutzen, nicht im Gesamtwert. Grund: T28, T36, T39 zeigen dort keine Unterschiede. → I39
  *Erledigt 03.12.: Der Endwert ist auf Glukose vor allem Rauschen (Rangkorrelation zweier Bewertungen 0.02).
  Glukose zählt jetzt nur für „schadet“ (`Reference.in_total`), `--alle-im-gesamtwert` rechnet wie bisher.
  Standard über 40 Seeds damit +0.14 [+0.08, +0.21]. Protokoll: `docs/versuche/2026-12-03_t44.md`.*
- [x] **T45** Ergebnisseite `docs/seite/index.html` auf Stand bringen (zuletzt 02.12.): Testreihe,
  Kombinationen, SB3, neuer Standard. → T1
  *Erledigt 03.12.: neue Abschnitte Testreihe, Bausteine, neuer Standard (Abbildung `img/testreihe.png`
  aus `plot_testreihe.py`), PPO und SAC, Aktionswahl oder Belohnung (T7); Fazit und offene Punkte nachgezogen.*

## Bis Anfang Januar

- [ ] **T8** Deciders als PR an probly: nach `probly/decider/action/` verschieben, Backends über
  `delayed_register` laden, Tests nach Backend aufteilen, Eintrag in `CHANGELOG.md`, vorher Issue. → I31
  *Stand 03.12.: umgesetzt im lokalen Branch `decider-action` (auf `main`, nicht gepusht): `probly.decider.action`,
  NumPy direkt, torch über `delayed_register`, Tests in `tests/probly/decider/action/`, Literatur, CHANGELOG.
  Pre-commit grün, ganze Testsuite besteht. Issue- und PR-Text: [`docs/probly_beitrag/pr_decider_action.md`](docs/probly_beitrag/pr_decider_action.md).
  Offen: mit den Betreuenden klären, an welches Repo; dann Issue, dann PR.*
- [ ] **T9** `mapping_seed` von Deep Sea als Einstellung herausführen und 5 Karten × 30 Seeds rechnen. → I4
- [ ] **T10** 15×15 mit größerem Budget: Holt Bootstrapped DQN + Prior auf? → I2
  ```sh
  python benchmark.py --envs deepsea15 --variants ens_switch_prior boot_prior --seeds $(seq 0 29) --steps 100000 --out results/agents/deepsea15_long
  ```
- [ ] **T11** σ entlang des optimalen Wegs loggen und mit dem Fehler |Q̄ − Q*| vergleichen, mit und
  ohne Prior. Das wird die Abbildung, die erklärt, warum der Prior hilft. → I9
- [x] **T12** Deep Sea 20×20 rechnen und die Skalierungskurve zeichnen (Schritte bis gelöst gegen N). → I5
  *Erledigt 03.12.: N = 10 bis 25, langes Budget, 20 Seeds. DQN 9, 1, 0, 0 von 20; Standard 19, 18, 17, 15;
  Basis 20, 16, 18, 12. Standard gegen Basis mit langem Budget nicht gesichert (69/80 gegen 66/80, p = 0.66).
  Schritte bis zur Lösung hängen am Wechselzeitpunkt (30 % des Budgets). Offen: ε-Phase in festen Schritten
  für eine saubere Kurve, mehr Seeds auf 25×25. Protokoll: `docs/versuche/2026-12-03_t12.md`.*
- [x] **T46** Budget-Kurve auf Deep Sea 15×15: Verschwindet der Vorsprung des Standards mit mehr Schritten? → T12
  *Erledigt 03.12.: 15.000 bis 60.000 Schritte, 20 Seeds. Standard 17, 19, 18, 18 von 20; Basis 13, 15, 17, 16.
  Der Abstand schrumpft von 4 auf 1 bis 2 Seeds: Der Standard hilft vor allem bei knappem Budget.
  `sh run_budget15.sh`, Protokoll: `docs/versuche/2026-12-03_t46.md`.*
- [x] **T47 bis T53** Folgeversuche zu T12 und T46, Nacht 03./04.12. (`caffeinate -i sh run_nacht_0412.sh`,
  Log `results/nacht_0412_log.txt`):
  - [x] T47: Standard je ohne einen Baustein auf 10×10 (langes Budget) und 15×15 (Testreihe), 20 Seeds.
    *Erledigt 04.12.: Dueling trägt den Vorsprung auf 15×15 (ohne 15/20 wie die Basis, mit 19/20);
    εz-greedy verzögert das Finden auf 10×10 (Median 9.000 statt 4.500). Protokoll: `2026-12-04_t47.md`.*
  - [x] T48: DQN auf 20×20 mit 500.000 Schritten. *Erledigt 04.12.: 0/20, kein Seed sieht das Ziel.
    Protokoll: `2026-12-04_t48.md`.*
  - [x] T49: Skalierung mit fester ε-Phase (5.000 Schritte), Standard und Basis, N = 10 bis 25, 30 Seeds.
    *Erledigt 04.12.: Hälfte gelöst nach 6.000, 15.000, 25.000, 67.500 Schritten, bei beiden gleich;
    Standard 107/120, Basis 98/120 (p = 0.14); kurze ε-Phase schadet nicht. Protokoll: `2026-12-04_t49.md`.*
  - [x] T50: Budget-Kurve auf 15×15 mit 40 Seeds je Budget. *Erledigt 04.12.: Standard 34, 38, 37, 37;
    Basis 28, 30, 35, 33 von 40 (15.000 bis 60.000 Schritte); bestätigt T46. Protokoll: `2026-12-04_t50.md`.*
  - [x] T51: 25×25 mit 40 Seeds. *Erledigt 04.12.: Standard 30/40, Basis 24/40 (p = 0.23); beide Hälften
    der Seeds 15 gegen 12. Stabil, nicht gesichert. Protokoll: `2026-12-04_t51.md`.*
  - [x] T52: MountainCar mit doppeltem Budget (100.000 Schritte). *Erledigt 04.12.: Standard 20/20 oben,
    Basis 10/20 (mit 50.000: 15 gegen 4). Der Abstand bleibt, anders als auf Deep Sea. Protokoll: `2026-12-04_t52.md`.*
  - [x] T53: Testreihe Seeds 40 bis 59 (Kernzahl mit 60 Seeds). *Erledigt 04.12.: IQM 0.66 gegen 0.55,
    +0.11 [+0.06, +0.17], schadet nirgends; auf Seeds 40 bis 59 allein +0.06 [−0.02, +0.16]. Protokoll: `2026-12-04_t53.md`.*
- [ ] **T54** Mit probly gegen die besten Verfahren ohne probly: SB3 DQN und PPO mit Zoo-Einstellungen,
  Zählbonus, unsere Agenten mit Zoo-Einstellungen (`ohne_probly.py`).
  - [x] Kurzes Budget, 20 Seeds. *Erledigt 04.12.: gleiche Zoo-Einstellungen, Standard gegen DQN +0.16
    [+0.00, +0.30] (besser auf MountainCar, Acrobot, CartPole, schlechter auf LunarLander), Basis −0.14.
    Standard ist das beste einzelne Verfahren über fünf Umgebungen (0.67, PPO 0.55), verliert aber gegen
    den Spezialisten je Umgebung (−0.27); Zählbonus auf Deep Sea gleichauf (18 gegen 19 von 20).
    Protokoll: `2026-12-04_t54.md`.*
  - [x] Kurzes Budget mit 40 Seeds. *Erledigt 05.12.: standard_zoo − dqn_zoo +0.10 [−0.02, +0.21], knapp nicht
    gesichert (LunarLander verliert deutlich); Standard bestes einzelnes Verfahren (0.67, PPO 0.53, SB3 DQN 0.35);
    Zählbonus auf Deep Sea 38/40 wie der Standard.*
  - [x] Zoo-Budget mit den Seeds 20 bis 39 (05.12.: 110 von 500 Läufen fertig, MountainCar fast ganz; `python ohne_probly.py --budget zoo --seeds $(seq 20 39)
    --setups standard sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo`). *Fertig 08.12., 1 Uhr: gleiche
    Zoo-Einstellungen +0.10 [+0.06, +0.16] mit 40 Seeds; LunarLander jetzt gesichert schlechter (p = 0.005).*
  - [x] Zoo-Budget (50.000 bis 120.000 Schritte). *Erledigt 05.12.: gleiche Zoo-Einstellungen, Standard gegen DQN
    +0.14 [+0.08, +0.23] gesichert (MountainCar, CartPole besser; LunarLander zweigeteilt). Mit unseren
    Einstellungen ist der Standard nicht mehr vor SB3 DQN (−0.06, nicht unterscheidbar). Zählbonus Deep Sea 20/20.*
  - [x] LunarLander: Standard mit Zoo-Einstellungen, aber späterem Wechsel zu UCB. *Erledigt 05.12.: hilft nicht
    (LunarLander 0.16 statt 0.46, MountainCar 10 statt 15 oben). Ursache offen.*
  - [ ] LunarLander: `mask_prob` 1.0 (jedes Mitglied sieht alle Daten) und UCB statt Thompson + UCB.
  - [ ] probly auf PPO (Weltmodell-Bonus) gegen PPO auf MountainCar und CartPole.
  - [ ] Umgebung, in der man Zustände nicht zählen kann, als Prüfstein gegen den Zählbonus.
- [ ] **T55** JAXtari: Sprites installieren (`python -m jaxtari.install_sprites`, Lizenzfrage selbst beantworten),
  `python jaxtari_pruefen.py` (Tempo, Bezugswerte), Bezugswerte in `suite.py` setzen, dann `sh run_jaxtari.sh`
  (Freeway mit DQN, Basis, Standard, 10 Seeds). Vorbereitet 05.12., siehe README, Abschnitt „JAXtari nutzen“.
  *05.12.: Ersatz-Sprites installiert, Prüfung und Probelauf auf Freeway, Pong und Breakout laufen durch,
  Bezugswerte gesetzt (Freeway 0 bis 21: „immer hoch“ schafft schon 21).*
  *Freeway gerechnet 05.12.: alle lernen etwa „immer hoch“ (Median 19 bis 21), keiner weicht aus. Standard am
  verlässlichsten (0.98 ± 0.07, kein Seed unter 17.7; DQN 3 und Basis 4 von 10 unter 15), mit 10 Seeds nicht
  gesichert. Protokoll: `docs/versuche/2026-12-05_t55.md`. Weiter: Freeway mit Budget `long`, ein schweres
  Explorationsspiel (Montezuma's Revenge, Venture).*
- [ ] **T56** Aus den neuen Branches (07.12.):
  - [x] LunarLander: Läuft der Lander bei uns auch ins Zeitlimit (schweben)? *Erledigt 07.12.: nein, er stürzt
    ab (Standard mit Zoo-Einstellungen: 79 % der späten Trainingsepisoden unter 200 Schritten, Return um −427;
    ohne probly 37 %, −75). Mit unseren Voreinstellungen schweben alle. Protokoll: `docs/versuche/2026-12-07_t56.md`.*
  - [x] LunarLander mit Sicherheits-Fallback (Andockstelle 3): bei großer Unsicherheit übernimmt der Regler aus
    Gymnasium (`gymnasium.envs.box2d.lunar_lander.heuristic`). Erster echter Test des Fallbacks in `deepsea`.
    *T57: schadet dem Standard (−0.07 statt 0.46), σ nicht besser als Zufall; DQN mit Regler im Test 0.96.*
  - [ ] LunarLander mit Zoo-Einstellungen: kleineres β (0.5) und `mask_prob` 1.0, um den Absturz zu verstehen.
  - [x] Bootstrap-Regel wie im Atari-Branch (`--double_q 2`: das Mittel der Köpfe wählt die nächste Aktion) auf
    LunarLander und der Testreihe ausprobieren. *T57: schadet der Erkundung (Deep Sea 11 statt 19 von 20,
    MountainCar 4 statt 15 von 20 oben); Voreinstellung bleibt `own`.*
  - [x] probly: Subensemble mit Flax geht laut Atari-Branch nicht. Nachstellen, dann Issue oder Beitrag.
    *Nachgestellt 07.12.: probly kann Flax NNX, nicht Linen (der Atari-Agent ist Linen); auch über
    `nnx.bridge` scheitert es. Issue-Entwurf: `docs/probly_beitrag/issue_flax_linen.md`. Absenden, sobald das
    Ziel-Repo geklärt ist (wie T8).*
  - [x] T57: Sicherheits-Fallback auf LunarLander und Bootstrap nach dem Mittel. *Ausgewertet 07.12.: beides
    hilft dem Standard nicht ([Protokoll](docs/versuche/2026-12-07_t57.md)).*
  - [ ] Schwelle des Fallbacks wandert (T57: 27.6 % statt 10 % Eingriffe, weil σ wächst). Quantil regelmäßig auf
    einer Stichprobe aus dem Replay-Puffer mit dem aktuellen Netz neu berechnen, wie im Glukose-Wrapper.
  - [ ] Gemeinsame Testumgebungen anbieten: LunarLander und Freeway gibt es jetzt in zwei Branches. Unser
    Bewertungsprotokoll (`suite.py`: 10 Punkte, 3 Episoden, Normierung, IQM) als Vorschlag für alle.
  - [ ] Fragen an die anderen Branches für den 21.12.: Atari ohne Unsicherheit (1 Kopf, ohne Neugier) als
    Vergleich; simglucose ein zweiter probly-Seed; Ball-Catching die Ergebnisdateien ins Repo.
- [x] **T58** Erkundung, die sich selbst einstellt: Bandit über β je Episode (I51). Bauen, auf LunarLander und
  Deep Sea prüfen, dann die Testreihe (Nacht 07./08.12.). *Ausgewertet 07.12.: hilft nicht (Testreihe −0.06,
  Zoo −0.26 gesichert, LunarLander −0.10 statt 0.46), obwohl er dort meist β = 0 wählt
  ([Protokoll](docs/versuche/2026-12-07_t58_t59.md)).*
- [x] **T59** Bessere Voreinstellungen (I52): Standard mit Netz 256×256, Batch 128, Target 250, Training alle 4
  Schritte mit 4 Updates auf der Testreihe, gegen den Standard; dazu DQN mit denselben Einstellungen, damit der
  Gewinn durch probly ehrlich bleibt (Nacht 07./08.12.). *Ausgewertet 07.12.: +0.07 nicht gesichert; hilft
  MountainCar und Acrobot, schadet CartPole (p < 0.001), Deep Sea 16 statt 19 von 20. Keine Voreinstellung;
  `auto` wählt es nicht mehr nach dem Budget. probly gegen DQN mit B: 0.73 gegen 0.33. Nachtrag 08.12. mit 40
  Seeds: +0.00 [−0.07, +0.08]; nur Acrobot besser, MountainCar 21 statt 34 von 40 oben, LunarLander 14 Abstürze.*
- [ ] **T60** Ensemble in einem Rechenschritt (I53): `vmap` über gestapelte Gewichte, bitgleiche Ergebnisse
  prüfen, Zeit messen.
- [ ] **T61** Neugier mit Weitblick (I54): eigener Wertkopf für die Unsicherheit, auf Deep Sea 20×20 und 25×25.
- [ ] **T62** Mehr Prüfsteine (I55): MinAtar und MiniGrid in `envs.py` und die Testreihe.
- [ ] **T63** Subensemble nachschärfen (`sh run_t63.sh`, Nacht 08./09.12.). Am 02.12. (T3) löste es 7 bis 8/10 statt
  10/10, σ fiel auf ein Viertel. Der Atari-Branch macht dasselbe erfolgreich, normiert aber die Uneinigkeit.
  Testreihe mit 20 Seeds: Subensemble wie am 02.12., mit normiertem σ (`ucb_scale=sigma`), mit dem Standard
  (Dueling-Köpfe seit 07.12.), dazu Rechenzeit gegen das Ensemble. (Standard + großes Netz entfällt nach T59.)
- [ ] **T64** Einstellungen automatisch wählen (`probly_rl.auto`).
  - [x] Stufe 1: kurze Messung mit Zufallsaktionen, Regeln mit Begründung (`auto.config(env, total_steps, verbose=True)`).
    *Gebaut 07.12.: unterscheidet schwere von leichter Erkundung richtig auf CartPole, MountainCar, LunarLander,
    Acrobot, Deep Sea, FrozenLake; Tests in `tests/test_probly_rl.py`.*
  - [ ] Stufe 2: schnelle Suche (Successive Halving) über wenige Kandidaten. Eine Einstellung ersetzt die
    Voreinstellung nur, wenn sie mit mehreren Seeds klar besser ist (Lehre aus T16). Kandidaten nach T58/T59:
    ε-Phase 0.15 oder 0.3. Nicht der Bandit, nicht das große Netz (B): mit 40 Seeds +0.00, hilft nur Acrobot
    und schadet Deep Sea, CartPole, MountainCar und LunarLander (Nachtrag 08.12. in T59).
  - [ ] Regeln prüfen: `auto.config` gegen den Standard auf der Testreihe (ehrlich, ob die Regeln helfen).
- [ ] **T13** Adapter, dessen Mitglieder Mittelwert und Varianz ausgeben (`het_net`), dazu die Regel
  Q̄ + β·σ_epistemisch − γ·σ_aleatorisch; Test auf `deep_sea_stochastic`. → I21
- [ ] **T26** Weg 2a: Weltmodell mit probly. Ein Ensemble sagt aus (s, a) den nächsten Zustand und die
  Belohnung voraus; seine Uneinigkeit wird zum Explorations-Bonus. Gemeinsam mit dem Glukose-Teil als
  allgemeine Fassung von dessen Dynamikmodell bauen. → I38, I37
- [x] **T14** LunarLander: normaler Agent gegen Agent mit probly, wie im Meeting besprochen. → I29
  *Erledigt durch die Testreihe (LunarLander mit 40 bis 60 Seeds), T54 und T56: mit unseren Voreinstellungen
  gleichauf (0.48 gegen 0.49), mit Zoo-Einstellungen schadet probly (0.26 gegen 0.77), der Lander stürzt ab.*
  ```sh
  python benchmark.py --envs lunarlander --variants dqn ens_eps ens_switch_prior --seeds 0 1 2 3 4 --budget long --out results/agents/lunarlander
  ```

## Bis zur Abgabe im Februar

- [ ] **T15** Ablationen: β, `switch_frac`, K, `mask_prob`, `prior_scale`, gemeinsames Target statt
  eines pro Mitglied. → I6
  *`switch_frac` gemessen 02.12. (mit `eps_decay_frac` gemeinsam): 10, 20, 30, 50 % schaden nirgends,
  10 % liegt vorn (IQM 0.47 gegen 0.39), nicht gesichert. Nächstes: 10 % gegen 30 % mit 10 Seeds,
  dann adaptiv umschalten (I15). Protokoll: `docs/versuche/2026-12-02_laenge_epsilon_phase.md`.*
- [x] **T16** Gleiches Tuning für alle Varianten, z. B. 20 Optuna-Versuche je Variante. → I7
  *Stand 03.12.: `tuning.py`, Zufallssuche mit denselben 30 Versuchen für DQN, Basis und Standard (Lernrate,
  Batch, Target-Update, Länge der ε-Phase; für die Ensembles dazu β und Prior-Gewicht), Testreihe ohne Glukose,
  Seeds 100 bis 102. Läuft im Anschluss an den Nachtlauf bis 10:30; weiter mit `python tuning.py --versuche 30 --bis 10:30`,
  Rangliste mit `python tuning.py --bericht`. Danach die Besten je Variante auf den Seeds 0 bis 39 bestätigen.*
  *Zwischenstand 04.12. (15 von 30 Versuchen, `results/tuning/summary_t16.txt`, IQM über 5 Umgebungen × 3 Seeds):
  DQN bester 0.35 (Voreinstellung 0.27), Basis bester 0.62 (Voreinstellung 0.41; Versuch 10: β = 4, Prior 1,
  Batch 32), Standard bester 0.73 (Voreinstellung 0.63). Die getunte Basis erreicht etwa den Standard mit
  Voreinstellungen. Nur 3 Seeds je Versuch, also stark verrauscht; erst die Bestätigung auf 40 Seeds zählt.*
  *Alle 30 Versuche fertig 04.12., 22:35: DQN bester 0.38 (Versuch 21), Basis 0.63 (Versuch 15), Standard 0.76
  (Versuch 23). Wie verrauscht das ist, zeigt Versuch 15 der Basis: fast die Voreinstellungen (Lernrate 6e-4 statt
  5e-4, sonst gleich), aber 0.63 statt 0.41. Bestätigung der drei Besten auf den Seeds 0 bis 39 läuft
  (`python tuning.py --bestaetigen`, Nacht 04./05.12.).*
  *Erledigt 05.12.: Bestätigung auf 40 Seeds, keine getunte Einstellung gesichert besser als ihre Voreinstellung
  (DQN −0.06 gesichert schlechter, Basis +0.03, Standard +0.04); Standard − DQN bleibt +0.47. Der getunte Standard
  schadet auf Acrobot und wird nicht übernommen. Protokoll: `docs/versuche/2026-12-05_t16.md`.*
- [ ] **T17** Weitere Adapter: BatchEnsemble, Masksembles (gibt es in diesem Fork), Laplace. → I20
- [ ] **T18** Regret-Kurven und IQM mit Konfidenzintervallen (`rliable`). → I8
- [ ] **T19** Galerie-Beispiel für probly: kleines Deep Sea in NumPy mit Ensemble + UCB. → I33
- [ ] **T20** Option `freeze_backbone=False` für probly's `subensemble` als PR, nach Rücksprache. → I32
- [ ] **T27** Weg 2b: Vorausschauen mit dem Weltmodell. Für jede Aktion 2 bis 3 Schritte im Kopf
  durchspielen und die Aktion mit dem besten vorgestellten Ergebnis wählen; die Unsicherheit wächst mit
  jedem Schritt und geht in die Bewertung ein. → I38
- [ ] **T21** Puffer für Review-Runden, schreiben, Präsentation. Die Abgabe nicht vom Merge eines PRs abhängig machen.

## Erledigt

- [x] DQN mit probly-Ensemble, UCB und Wechsel ε → UCB (`agents.py`)
- [x] Randomized Prior Functions: 15×15 von 7/30 auf 22/30
- [x] Vergleich mit Bootstrapped DQN + Prior, 30 Seeds, Fisher-Tests
- [x] Vergleich bei gleicher Rechenzeit (DQN mit 6 Updates pro Schritt oder 6× so vielen Schritten)
- [x] Gewichtete Bellman-Updates (SUNRISE) als Option
- [x] Erster Test auf der Glukose-Simulation
- [x] Blueprint `probly_rl` mit Adaptern für Ensemble, MC-Dropout und Subensemble
- [x] Regeln zur Aktionswahl im probly-Stil (`probly_contrib/decider_action`)
- [x] MC-Dropout gegen Ensemble: 8/30 gegen 30/30 auf 10×10
- [x] Fehler in probly gefunden (Varianzzerlegung ignoriert Gewichte), Issue-Entwurf geschrieben
- [x] Auf die probly-Version dieses Forks umgestellt, Ergebnisse bitgleich
