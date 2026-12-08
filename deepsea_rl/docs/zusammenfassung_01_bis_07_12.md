# Was seit Dienstag, 01.12., passiert ist

Stand: Dienstag, 08.12.2026, 9 Uhr. Branch `deepsea`, 84 Commits seit dem 01.12. Ausführlich in
[`BACKLOG.md`](../BACKLOG.md) (Zeitleiste), [`docs/versuche/`](versuche/README.md) (ein Protokoll je Versuch)
und [`TODO.md`](../TODO.md).

## In sechs Sätzen

1. **probly hilft bei gezielter Exploration messbar.**
   - Der neue Standard (`ens_rainbow`) ist auf einer Testreihe aus sechs Umgebungen gesichert besser als die
     bisherige Basis: +0.11 [+0.06, +0.17] über 60 Seeds. Er schadet in keiner Umgebung.
   - Auf Deep Sea löst DQN ab 20×20 keinen Seed mehr, auch nicht mit fünffachem Budget. Standard und Basis
     lösen 60 bis 93 %.
2. **Der Vorsprung kommt nicht von ungleichem Tuning.** Gleiche Zufallssuche für alle drei Varianten, die
   Besten auf 40 Seeds nachgerechnet: Keine getunte Einstellung ist besser als ihre Voreinstellung.
   Standard − DQN bleibt +0.47.
3. **Gegen starke Verfahren ohne probly wird der Vorsprung kleiner, bleibt aber.**
   - Mit Einstellungen, die andere für diese Umgebungen abgestimmt haben (rl-baselines3-zoo), verbessert
     probly DQN auf drei von vier Umgebungen: +0.10 [+0.06, +0.16] mit passendem Budget und 40 Seeds.
   - Den Spezialisten je Umgebung schlägt es nicht: PPO auf MountainCar, ein Zählbonus auf Deep Sea.
4. **LunarLander ist die Schwachstelle.** Dort schadet probly, und zwar in zwei Branches unabhängig
   voneinander. Bei uns stürzt der Lander ab, im LunarLander-Branch schwebt er.
5. **Über alle sechs RL-Branches im Team hinweg:** Unsicherheit hilft beim Finden seltener Belohnungen
   (Deep Sea, Montezuma im Atari-Branch, Glukose-Bonus). Sie schadet, wo Fehler beim Erkunden teuer sind
   (LunarLander) oder Vielfalt zählt (Ball-Catching).
6. **Fünf naheliegende Verbesserungen haben wir am 07.12. geprüft, keine hilft dem Standard.** Ein
   Sicherheits-Regler auf LunarLander, die Bootstrap-Regel aus dem Atari-Branch, ein Bandit über die Stärke der
   Erkundung, ein größeres Netz und beides zusammen. Der Standard bleibt, wie er ist. probly bleibt auch mit
   großem Netz der größere Hebel (0.73 gegen 0.33 für DQN). Das große Netz ist mit 40 Seeds (08.12.) im Mittel
   gleich gut, schadet aber auf vier von fünf Umgebungen.

## Zeitleiste

| Tag | Was passiert ist |
|---|---|
| **Di 01.12.** | Branch `deepsea` im Team-Fork angelegt: DQN mit probly-Unsicherheit und der Baukasten `probly_rl`. |
| **Mi 02.12.** | Endziel-Vorschlag (Baukasten mit drei Andockstellen) in `UEBERSICHT.md`. Vergleich mit dem Glukose-Branch. Testreihe `suite.py` gebaut (6 Umgebungen, IQM mit Bootstrap-Intervall, „schadet nirgends“ mit Mann-Whitney). Versuche: Blick in die Zukunft (negativ), Subensemble, UCB oder Prior, β normalisieren (negativ), Länge der ε-Phase. |
| **Nacht 02./03.** | Kombinationen mit Rainbow-Bausteinen, Bestätigung mit 10 Seeds, Bausteine zusammen, Feineinstellung, probly mit PPO und SAC, Ablation, Deep Sea mit 30 Seeds. |
| **Do 03.12.** | Neuer Standard `ens_rainbow` (Dueling, Prioritized Replay, Thompson + UCB, εz-greedy). Bestätigt auf frischen Seeds. Aktionswahl gegen Bonus (T7). Skalierung Deep Sea 10 bis 25 (T12), Budget-Kurve (T46). Folien-Entwurf, Vorschlag zur Ablage von `probly_rl`, Decider-PR vorbereitet (Branch `decider-action`, nicht gepusht). `BACKLOG.md` eingeführt. |
| **Nacht 03./04.** | T47 bis T53 (Bausteine einzeln, DQN mit 500.000 Schritten, feste ε-Phase, 40 und 60 Seeds), Tuning gestartet. |
| **Fr 04.12.** | Dokument und Erklärseite für das Team. **T54:** Vergleich mit stable-baselines3 und Zählbonus. Danach alle Übersichten ehrlich nachgezogen. |
| **Nacht 04./05.** | Tuning fertig und bestätigt (T16), T54 mit Zoo-Budget, späterem Wechsel und 40 Seeds. |
| **Sa 05.12.** | JAXtari nutzbar gemacht (Prüfskript, Bezugswerte, Tests) und Freeway gerechnet (T55). |
| **Mo 07.12., Vormittag** | Neue Branches gelesen und verglichen (Atari, LunarLander, neue Läufe in simglucose und Ball-Catching). T56 (Absturz statt Schweben). T57 gebaut und gestartet (Sicherheits-Fallback, Bootstrap-Regel). Flax-Problem von probly nachgestellt. Diese Zusammenstellung. |
| **Mo 07.12., Nachmittag** | Anleitung zum Einbauen von `probly_rl`. Ideen I51 bis I56, Todos T58 bis T64. `probly_rl` als installierbares Paket mit Selbsttest, `predict()` und `DiscretizeActions`. `probly_rl.auto` (Einstellungen nach kurzer Messung, T64 Stufe 1). Subensemble mit Dueling-Köpfen, T63 vorbereitet. **T57 ausgewertet.** |
| **Mo 07.12., Abend** | T58 und T59 gerechnet (Bandit, großes Netz) und **ausgewertet**; `auto` danach angepasst. Zoo-Budget mit den Seeds 20 bis 39 zu Ende gerechnet (fertig 08.12., 1 Uhr). |
| **Di 08.12., früh** | T54 mit 40 Seeds ausgewertet (+0.10 statt +0.14, weiter gesichert). Großes Netz (T59) mit 20 weiteren Seeds: der Vorteil verschwindet (+0.00). `auto` und Anleitung angepasst. |

## Alle Versuche mit Ergebnis

✓ = gesichert (95-%-Intervall ohne 0 oder p < 0.05), ~ = Tendenz, nicht gesichert, ✗ = negatives Ergebnis.
Die Protokolle stehen in [`docs/versuche/`](versuche/README.md).

### Was macht den Agenten besser? (Deep Sea und Baukasten)

| Test | Frage | Ergebnis | |
|---|---|---|---|
| UCB oder Prior (T4) | Braucht es ε-Phase, UCB, Prior? | 10×10: ε → UCB + Prior 30/30, UCB oder ε allein 26/30. Der Prior trägt den Großteil (15×15: 22/30 mit, 7/30 ohne). | ~ |
| Subensemble (T3) | Ein Rumpf mit Köpfen statt ganzer Netze? | 7 bis 8/10 statt 10/10, σ fällt auf ein Viertel | ~ |
| Blick in die Zukunft (T22, T23) | Unsicherheit ins Lernziel, n-Schritt-Returns? | Keine Einstellung besser, großer Bonus schadet | ✗ |
| β normalisieren (T25) | Ein β für alle Umgebungen? | Kein β passt Deep Sea und CartPole zugleich | ✗ |
| Länge der ε-Phase (T15) | 10, 20, 30, 50 %? | Keine schadet, 10 % vorn (0.47 gegen 0.39) | ~ |
| Aktionswahl oder Bonus (T7) | Wo wirkt die Unsicherheit bei DQN? | UCB 30/30 und 21/30, Bonus 11/30 und 5/30 | ✓ |
| Welcher Baustein trägt? (T47) | Standard je ohne einen Baustein | Dueling trägt Deep Sea 15×15; εz-greedy verzögert das Finden auf 10×10 | ✓ |

### Testreihe und neuer Standard

| Test | Frage | Ergebnis | |
|---|---|---|---|
| Ausgangslage (T24, T28) | 5 Varianten, 6 Umgebungen | ε → UCB + Prior vorn (0.39 gegen 0.28), schadet nirgends | ~ |
| Kombinationen (T29) | Rainbow-Bausteine mit probly | Sechs von acht schaden nirgends; Pessimismus und IDS ohne ε-Phase schaden | ~ |
| Bausteine zusammen (T30, T31) | Alles zusammen | Nur mit εz-greedy ein Gewinn: 0.60 gegen 0.43 | ✓ |
| Feineinstellung (T32), μ = 3 (T37) | Pessimismus, μ, IDS | Pessimismus schadet, μ = 2 bleibt | ✗ / ~ |
| Ablation (T34) | Bausteine ohne probly | DQN mit denselben Bausteinen nur 0.31 statt 0.60 | ✓ |
| 20 Seeds (T36), frische Seeds (T42) | Hält der Standard? | +0.11 [+0.03, +0.21]; auf den Seeds 20 bis 39 +0.19 | ✓ |
| σ in der Priorität (T38, T41) | Braucht Prioritized Replay σ? | Nein: +0.00 [−0.07, +0.08] | ✗ |
| Ohne Prioritized Replay (T43) | Geht es ohne? | Schadet auf MountainCar (10/20 statt 17/20) | ✓ |
| Glukose (T39, T44) | Unterscheidet Glukose die Varianten? | Nein, vor allem Rauschen; zählt nur noch für „schadet“ | – |
| **60 Seeds (T53)** | **Kernzahl** | **IQM 0.66 gegen 0.55, +0.11 [+0.06, +0.17], schadet nirgends** | ✓ |

### Skalierung und Budget

| Test | Frage | Ergebnis | |
|---|---|---|---|
| Skalierung (T12) | Deep Sea 10 bis 25 | ab 20×20 DQN 0/40, Standard 32/40, Basis 30/40 | ✓ |
| DQN mit 500.000 Schritten (T48) | Liegt es am Budget? | DQN 0/20 auf 20×20 | ✓ |
| Feste ε-Phase (T49) | Wie schnell? | Hälfte gelöst nach etwa N² Schritten, beide gleich schnell | ✓ |
| Budget-Kurve (T46, T50) | Wann hilft der Standard? | Vor allem bei knappem Budget (34/40 gegen 28/40 bei 15.000 Schritten) | ~ |
| 25×25 mit 40 Seeds (T51) | Größtes Gitter | 30/40 gegen 24/40, p = 0.23 | ~ |
| MountainCar doppeltes Budget (T52) | Holt die Basis auf? | Nein: 20/20 gegen 10/20 | ✓ |

### Ist der Vergleich fair? (Tuning und Verfahren ohne probly)

| Test | Frage | Ergebnis | |
|---|---|---|---|
| **Gleiches Tuning (T16)** | Holt DQN mit Tuning auf? | Nein: keine getunte Einstellung besser, Standard − DQN bleibt +0.47; die Suche mit 3 Seeds wählt vor allem Glück | ✓ |
| **T54, kurzes Budget, 40 Seeds** | Gegen SB3 DQN, PPO, Zählbonus | Standard bestes einzelnes Verfahren (0.67, PPO 0.53, SB3 DQN 0.35). Gegen den Spezialisten je Umgebung −0.26. Gleiche Zoo-Einstellungen: +0.10 [−0.02, +0.21] | ✓ / ~ |
| **T54, Zoo-Budget** | Mit dem Budget, für das die Einstellungen gemacht sind | Gleiche Einstellungen: **+0.10 [+0.06, +0.16]** mit 40 Seeds (20 Seeds: +0.14). Mit unseren Einstellungen gleichauf mit SB3 DQN. Zählbonus Deep Sea 40/40 | ✓ |
| T54, später Wechsel | Liegt LunarLander am frühen Wechsel? | Nein, noch schlechter (0.16 statt 0.46) | ✗ |
| T56 | Schwebt unser Lander wie im anderen Branch? | Nein, er stürzt ab (79 % der späten Episoden unter 200 Schritten) | – |

### Andere Algorithmen und Umgebungen

| Test | Frage | Ergebnis | |
|---|---|---|---|
| probly mit PPO und SAC (T33) | Wirkt probly in fertigen Algorithmen? | PPO + Weltmodell-Bonus Deep Sea 10×10 9/10 statt 2/10; SAC + OAC MountainCarContinuous 8/10 statt 0/10 | ✓ |
| JAXtari Freeway (T55) | Geht JAXtari? | Ja. Alle lernen „immer hoch“ (etwa 21), Standard am verlässlichsten | ~ |
| Flax-Subensemble | Warum nutzt der Atari-Branch probly nicht? | probly kann Flax NNX, nicht Linen; Issue-Entwurf | – |

### Verbesserungen am Standard (07.12.)

| Test | Frage | Ergebnis | |
|---|---|---|---|
| Sicherheits-Fallback (T57) | Rettet ein Regler den Standard auf LunarLander? | Nein: −0.07 statt 0.46; σ nicht besser als Zufall | ✗ |
| Bootstrap nach dem Mittel (T57) | Hilft die Regel des Atari-Branchs? | Nein: Deep Sea 11 statt 19 von 20, MountainCar 4 statt 15 von 20 oben | ✗ |
| Bandit über β (T58) | Stellt sich die Erkundung selbst ein? | Wählt sinnvoll, hilft aber nicht: −0.06, mit Zoo-Einstellungen −0.26 | ✗ |
| Großes Netz (T59) | 256 × 2 mit Zoo-Werten als Voreinstellung? | Mit 40 Seeds +0.00; nur Acrobot besser, Deep Sea und CartPole gesichert schlechter, LunarLander 14 von 40 abgestürzt | ✗ |
| probly mit großem Netz (T59) | Hängt der Gewinn an kleinen Netzen? | Nein: 0.73 gegen 0.33 für DQN mit demselben Netz | ✓ |

Die Einzelheiten:

#### T57 (fertig 07.12., 14:23): Fallback und Bootstrap-Regel helfen nicht

- **Sicherheits-Fallback auf LunarLander:** Bei großer Unsicherheit übernimmt der Regler aus Gymnasium.
  - Der Standard wird schlechter (−0.07 statt 0.46, p = 0.012; 12 statt 4 von 20 Seeds stürzen ab).
  - Der Fallback nach σ ist nicht besser als ein zufälliger mit gleicher Rate (p = 0.95).
  - DQN ohne probly mit Regler auch im Test: 0.96, 13 von 20 gelandet. Das liegt am Regler, nicht an probly.
  - Fehler im Aufbau: Die Schwelle wandert mit dem wachsenden σ (27.6 % statt 10 % Eingriffe).
- **Bootstrap-Regel aus dem Atari-Branch** (das Mittel der Mitglieder wählt die nächste Aktion): kostet die
  Erkundung. Deep Sea 11 statt 19 von 20 (p = 0.001), MountainCar mit Zoo-Einstellungen 4 statt 15 von 20 oben.
  CartPole und LunarLander etwas besser, nicht gesichert.
- [Protokoll](versuche/2026-12-07_t57.md).

#### T58 und T59 (fertig 07.12., 20:54): Bandit und großes Netz werden nicht Voreinstellung

- **Bandit über β (T58):** Testreihe −0.06 (nicht gesichert), mit Zoo-Einstellungen −0.26 (gesichert). Er wählt
  auf dichten Aufgaben meist β = 0, und es wird trotzdem nicht besser.
- **Großes Netz (T59):** Mit 20 Seeds +0.07 nicht gesichert, besser auf MountainCar und Acrobot. Mit 20 weiteren
  Seeds (08.12. früh) bleibt davon nichts: +0.00 [−0.07, +0.08].
  - Nur Acrobot gesichert besser (1.05 statt 0.99).
  - Gesichert schlechter auf Deep Sea (32 statt 38 von 40 gelöst) und CartPole.
  - MountainCar: 21 statt 34 von 40 Seeds kommen oben an. LunarLander: 14 von 40 Seeds stürzen ab, beim
    Standard keiner.
  - `auto` wählt das große Netz nicht und weist auch nicht mehr darauf hin. Kein Kandidat für T64 Stufe 2.
- probly gegen DQN mit großem Netz: 0.73 gegen 0.33. Der Gewinn durch probly hängt nicht an den kleinen Netzen.
- [Protokoll](versuche/2026-12-07_t58_t59.md).

## Was gebaut wurde

- **`probly_rl`** (der Baukasten):
  - `AgentConfig.standard()`.
  - Rainbow-Bausteine als Einstellungen (Dueling, Prioritized Replay, εz-greedy, Thompson + UCB, IDS, NoisyNets).
  - Subensemble mit Prior je Kopf.
  - `WorldModelBonus` mit Fallback und `OptimisticSAC` für stable-baselines3.
  - Neu am 07.12.:
    - Sicherheits-Fallback im DQN (`fallback=`, Regel nach σ oder zufällig, auch im Test), Bootstrap-Regel nach
      dem Mittel, Bandit über β (`beta_arms`), Dueling-Köpfe im Subensemble. Alles abschaltbar, Voreinstellung
      unverändert.
    - **Installierbares Paket** (`pip install -e deepsea_rl`, enthält `probly_rl` und `probly_contrib`) mit
      Selbsttest `python -m probly_rl` (etwa 30 Sekunden).
    - `agent.predict(obs)` wie bei stable-baselines3, `DiscretizeActions` für stufenlose Aktionen.
    - **`probly_rl.auto`:** misst die Umgebung mit ein paar Zufallsepisoden und wählt Einstellungen mit
      Begründung (`auto.config(env, total_steps, verbose=True)`). Nach T59 bleibt das Netz beim Standard.
    - **Anleitung** für andere Teams: [`probly_rl_anleitung.md`](probly_rl_anleitung.md), alle Beispiele
      ausgeführt, mit häufigen Fehlern und den Lehren aus den Versuchen.
  - Läuft ohne den Rest von `deepsea_rl`.
- **Werkzeuge:**
  - `suite.py`: Testreihe.
  - `tuning.py`: fortsetzbares Tuning mit Bestätigung.
  - `ohne_probly.py`: Vergleich mit SB3 und Zählbonus, mit Uhrzeit-Grenze.
  - `jaxtari_pruefen.py`.
  - `plot_skalierung.py`, `plot_testreihe.py`.
  - Nachtskripte `run_*.sh`.
- **Tests:** 152 schnelle Tests, dazu 82 längere End-to-End-Tests für alle Umgebungen, auch JAXtari.
- **Für probly selbst:**
  - Aktions-Decider (UCB, LCB, Thompson, Thompson + UCB, IDS) im lokalen Branch `decider-action`, bereit für den PR.
  - Issue-Entwürfe zu gewichteter Varianz und zu Flax Linen.

## Dokumente und Seiten

| Was | Wo |
|---|---|
| Ergebnisseite | `docs/seite/index.html` |
| Erklärung für das Team, ohne RL-Vorwissen | [online](https://claude.ai/artifact/DEffDHoxzaR5vsizN1v8ry), `docs/seite/fuer_das_team.html` |
| Vergleich der sechs RL-Branches | [online](https://claude.ai/artifact/Xv1ATqqgEm8horEHkxTLqe), `docs/seite/branches_vergleich.html` |
| Dokument fürs Teamtreffen | [online](https://claude.ai/artifact/1W1btMVNtnz32LY8hoYNVK) |
| Folien-Entwurf für den 21.12. | [online](https://claude.ai/artifact/YGVgPLiygZ1bM27or2GQm3) (privat) |
| Endziel, Ideen, Branch-Vergleich | `UEBERSICHT.md` |
| Anleitung zum Einbauen von `probly_rl` | [`probly_rl_anleitung.md`](probly_rl_anleitung.md) |

## Die anderen Branches (gelesen am 07.12.)

| Branch | Ergebnis mit Unsicherheit |
|---|---|
| `simglucose` | besser, 1 Seed: Zeit im Zielbereich 90.7 % statt 81 bis 82.5 % |
| `RobotArm_SlideStop` | gemischt, 3 Seeds |
| `robotic-arm-ball-catching` | schlechter: 73.7 % statt 80.7 % gefangen; neue Auswahlregeln ohne Ergebnisdateien |
| `atari-uncertainty-agent` | ohne probly (Flax Linen); 4 Spiele über Menschen-Niveau; kein Vergleich ohne Unsicherheit |
| `feature/lunarlander-risk-aware-exploration` | schlechter: Return 0.5 statt 129, der Lander schwebt |

## Offene Todos

**Bis zur Vorstellung am 21.12.**
- T63: Subensemble nachschärfen (`sh run_t63.sh`, braucht eine Nacht, etwa 10 Stunden).
- T64 Stufe 2: schnelle Suche über wenige Kandidaten je Umgebung (Länge der ε-Phase; das große Netz nicht mehr); prüfen, ob
  `auto` gegen den Standard hilft.
- Schwelle des Fallbacks auf eine Stichprobe aus dem Puffer umstellen (T57).
- Folien auf die Geschichte über alle Branches umbauen, mit Querschnitt-Tabelle und LunarLander (T1, T5).
- Mit dem Team klären:
  - Ablage von `probly_rl` (T2).
  - Ziel-Repo für Decider-PR und Issues (T8, T6, Flax).
  - Abstimmung mit dem Glukose-Team (T7).
- Fragen an die anderen Teams:
  - Atari: ein Vergleich ohne Unsicherheit.
  - simglucose: ein zweiter probly-Seed.
  - Ball-Catching: die Ergebnisdateien ins Repo.
- Gemeinsame Testumgebungen anbieten: LunarLander und Freeway gibt es in zwei Branches.

**Weitere Versuche, je ein paar Stunden**
- LunarLander mit kleinerem β und `mask_prob` 1.0 (T56).
- T60 bis T62: Ensemble in einem Rechenschritt, Neugier mit Weitblick, MinAtar und MiniGrid als Prüfsteine.
- probly auf PPO gegen PPO auf MountainCar und CartPole (T54).
- Eine Umgebung, in der man Zustände nicht zählen kann, als Prüfstein gegen den Zählbonus (T54).
- Freeway mit längerem Budget, ein schweres Explorationsspiel in JAXtari (T55).

**Bis Januar und Februar**
- Deep Sea mit mehreren Karten (T9).
- Bootstrapped DQN mit mehr Budget (T10).
- σ gegen den echten Fehler der Q-Werte (T11).
- Aleatorisch und epistemisch trennen (T13).
- Weltmodell (T26, T27).
- Weitere Adapter (T17).
- Regret-Kurven (T18).
- Galerie-Beispiel für probly (T19).
- Ablationen (T15).
- Puffer für Schreiben und Präsentation (T21).

**Aufgeräumt in `TODO.md` (07.12.):** T3 und T14 abgehakt (gemessen bzw. durch Testreihe, T54 und T56
erledigt). Bei T7 fehlt nur noch die Abstimmung mit dem Glukose-Team. T57, T58 und T59 abgehakt.

## Panne am 07.12.

Ein `uv run` im Ordner `deepsea_rl` hat wegen der neuen `pyproject.toml` die Python-Umgebung angepasst: für etwa
zehn Minuten probly von PyPI statt aus dem Team-Fork, und setuptools ohne `pkg_resources`.
- Die laufenden Prozesse hatten das richtige probly schon geladen. probly ist wieder aus dem Fork installiert,
  alle Tests laufen.
- Wegen setuptools fehlte in T58/T59 zuerst Glukose. Die 80 Läufe wurden am Abend nachgerechnet.
- Lehre: `uv run` nur im Repo-Wurzelordner; in `deepsea_rl` immer `.venv/bin/python`.
