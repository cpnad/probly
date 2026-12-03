# Backlog

Was sich geändert hat, was getestet wurde, was herauskam und was daraus als Nächstes folgt.
Stand: **03.12., 14:00** (letzter Test T43).

Die anderen Listen bleiben, wofür sie da sind: [`TODO.md`](TODO.md) hat alle Aufgaben nach Termin,
[`IDEEN.md`](IDEEN.md) alle Ideen nach Thema, [`UEBERSICHT.md`](UEBERSICHT.md) ordnet die Ideen den
Bausteinen des Endziels zu, und [`docs/versuche/`](docs/versuche/README.md) hat ein Protokoll je Versuch.
Diese Datei verbindet sie in einer Zeitleiste.

**Abkürzungen:**
- **Basis:** ε → UCB + Prior (`ens_switch_prior`)
- **D:** Dueling
- **P:** Prioritized Replay; bis T42 mit σ in der Priorität (`per_sigma`), wenn nicht anders gesagt,
  im Standard seit T42 nur nach TD-Fehler
- **T:** Thompson + UCB nach der ε-Phase
- **εz:** εz-greedy mit μ = 2
- **IQM:** normierter Return am Ende, zusammengefasst über die sechs Umgebungen der Testreihe
  (Deep Sea 15×15, MountainCar, Acrobot, CartPole, LunarLander, Glukose); in Klammern das
  95-%-Intervall
- **gesichert:** Intervall der Differenz schließt 0 aus oder Test mit p < 0.05

## Stand in Kürze

- **Standard:** D + P + T + εz ohne σ in der Priorität, als Variante `ens_rainbow`. Gegen die Basis
  IQM 0.61 zu 0.46, Differenz +0.15 [+0.09, +0.21] über 40 Seeds, schadet in keiner Umgebung (T36, T41,
  T42). Gesichert besser auf Deep Sea (38/40 gegen 30/40) und MountainCar (34/40 gegen 8/40 oben).
- **Keine Auswahl-Verzerrung erkennbar:** Auf den Seeds 20 bis 39, die bei der Auswahl der Bausteine
  nicht beteiligt waren, ist der Gewinn genauso groß (+0.19 [+0.12, +0.27], T42).
- **probly trägt den Gewinn:** Dieselben Bausteine auf einem DQN ohne probly kommen nur auf IQM 0.31
  und lösen Deep Sea nicht (T34).
- **Jeder Baustein hat seine Aufgabe:** Dueling für Deep Sea (T35), Prioritized Replay für MountainCar
  (ohne: 10/20 statt 17/20 oben, T43), εz-greedy für den Gesamtgewinn (T31). Überflüssig ist nur σ in
  der Priorität; mit σ kostet LunarLander gesichert etwas (T41, T42).
- **Schwachstellen:** Glukose unterscheidet die Einstellungen kaum (T36, T39). CartPole liegt etwa
  gleichauf mit der Basis, der Standard gewinnt dort nichts.
- **stable-baselines3:** Weltmodell-Bonus für PPO und Optimistic Actor-Critic für SAC wirken, beide
  mit 10 Seeds gesichert (T33).

## Nächste Schritte

Abgeleitet aus den Ergebnissen unten. Offene Todos (T44, T45) stehen auch in [`TODO.md`](TODO.md).

### Jetzt: Testreihe nachschärfen

| # | Schritt | Warum (Ergebnis) | Bezug |
|---|---|---|---|
| 1 | **T44** Glukose in der Testreihe klären | Der frühere Vorsprung war Zufall (T36), beim zweiten Patienten liegen alle gleichauf (T39), normiert liegen alle nahe 0 (T28). In T42 ist der Standard dort zwar gesichert besser, hat aber den schlechtesten Einzel-Seed (364). Entweder Bezugswerte in `REFERENCES` anpassen oder Glukose nur noch für „schadet“ nutzen und nicht im Gesamtwert. | T28, T39, T42, I39 |

Befehle (im Ordner `deepsea_rl` mit aktiver `.venv`, Setup im [`README.md`](README.md)):

```sh
# Standard als Einstellung (rechnet wie ens_rainbow); so werden die vorhandenen 40 Seeds je Umgebung wiederverwendet
STD="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
python suite.py --report-only --name summary_t42_40seeds --basis ens_switch_prior --seeds $(seq 0 39) --setups ens_switch_prior "$STD"
```

### Bis zur Vorstellung am 21.12.

| # | Schritt | Warum (Ergebnis) | Bezug |
|---|---|---|---|
| 2 | Folie mit dem Endziel und den Belegen | Jetzt mit klarer Botschaft: probly trägt den Gewinn (T34), +0.15 gesichert über 40 Seeds, auch auf frischen Seeds (T42), Dueling löst Deep Sea 15×15 in 29/30 statt 22/30 (T35), probly wirkt auch in PPO und SAC (T33). | T1, T5 |
| 3 | **T45** Ergebnisseite `docs/seite/index.html` nachziehen | Zuletzt am 02.12. geändert; Testreihe, Kombinationen und SB3 fehlen. | T1 |
| 4 | Mit dem Team `simglucose` abstimmen | Der Weltmodell-Bonus (`WorldModelBonus`) ist eine allgemeine Fassung ihres Wrappers und wirkt mit PPO (T33). Gute Grundlage, um eine gemeinsame Version zu bauen, danach Aktionswahl gegen Belohnung auf Deep Sea (I35). | T7, I37 |
| 5 | Deciders als PR an probly vorbereiten | Der Prototyp hat jetzt auch IDS und Thompson + UCB; Thompson + UCB ist Teil des Standards. | T8, I31 |
| 6 | Ablage von `probly_rl` klären | Voraussetzung, damit andere Teilprojekte den neuen Standard nutzen können. | T2 |

### Bis zur Abgabe im Februar

| # | Schritt | Warum (Ergebnis) | Bezug |
|---|---|---|---|
| 7 | Gleiches Tuning für alle Varianten | `ens_rainbow` wurde auf der Testreihe ausgewählt, DQN nicht abgestimmt. Ohne gleiches Budget ist der Vergleich mit DQN angreifbar. | T16, I7 |
| 8 | Deep Sea 20×20 und Skalierungskurve mit `ens_rainbow` | Dueling hat auf 15×15 den größten Einzeleffekt (T35); ob der mit N wächst, zeigt erst die Kurve. | T12, I5 |
| 9 | σ mit dem echten Fehler vergleichen | Erklärt, warum Prior und Dueling helfen; Abbildung für die Abgabe. | T11, I9 |
| 10 | OAC: σ aus vielen Critics, Lernziel aus zwei (REDQ) | 5 Critics machen das Lernziel zu pessimistisch (T33, nicht gesichert). | I47 |
| 11 | Weltmodell-Bonus für MountainCar | PPO scheitert dort auch mit β = 1 (T33). | I48 |
| 12 | μ von εz-greedy an σ koppeln | Allein ist μ = 3 besser, in der Kombination μ = 2 (T37). | I49 |

### Abgeschlossen, nicht weiter verfolgen

| Ansatz | Ergebnis | Test |
|---|---|---|
| Unsicherheit ins Lernziel (`target_bonus`) | großer Bonus schadet, kleiner neutral | T22 |
| n-Schritt-Returns (`n_step`, `n_step_frac`) | kein klarer Gewinn | T23 |
| β normalisieren (`ucb_scale`) | kein β passt für Deep Sea und CartPole zugleich | T25 |
| Pessimistisches Lernziel (`target_pessimism`) | schadet auch mit α = 0.1 | T29, T32 |
| NoisyNets statt ε | bringen DQN nichts | T29 |
| σ in der Priorität (`per_sigma`) | kein Beitrag (+0.01 [−0.04, +0.05] über 40 Seeds), kostet auf LunarLander | T38, T41, T42 |
| Prioritized Replay weglassen (D + T + εz) | schadet gegen den Standard auf MountainCar (p = 0.004) | T34, T43 |
| εz-greedy mit μ = 1.5 | schlechter als μ = 2 | T32 |

## Verlauf

Neueste oben. Commits beziehen sich auf den Branch `deepsea`.

### 03.12., Nachmittag (Lauf 11:16 bis 14:00)

**Änderungen am Code**

| Zeit | Änderung | Beleg |
|---|---|---|
| 14:00 | `ens_rainbow` ohne σ in der Priorität (`per_sigma=0`), Test angepasst | dieser Commit |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T43 | Geht es ohne Prioritized Replay? (D + T + εz, 20 Seeds) | Nein: gegen die Basis +0.09 [+0.01, +0.19], gegen den Standard schadet es auf MountainCar (10/20 statt 17/20 oben, p = 0.004), Gesamtwert gleich (−0.02 [−0.10, +0.06]). | P bleibt | [t43](docs/versuche/2026-12-03_t43.md) |
| T42 | Hält der neue Standard auf frischen Seeds 20 bis 39? Mit oder ohne σ? | **Ja: +0.17 [+0.10, +0.25] mit σ, +0.19 [+0.12, +0.27] ohne σ**, schadet nirgends, gesichert besser auf Deep Sea, MountainCar, Glukose. Über 40 Seeds ohne σ +0.15 [+0.09, +0.21]; mit σ kostet LunarLander gesichert (−24.3 gegen −9.2, p = 0.004). | `ens_rainbow` ohne σ | [t42](docs/versuche/2026-12-03_t42.md) |

### 03.12., vormittags nach den Nachttests

**Änderungen**

| Zeit | Änderung | Beleg |
|---|---|---|
| nach 09:49 | `deepsea_rl/` von den Pre-commit-Checks des Hauptrepos ausgenommen (`pyproject.toml`: ty, `.pre-commit-config.yaml`: alle Hooks). Der Ordner hat eigene Abhängigkeiten (gymnasium, bsuite, stable-baselines3), die im probly-venv fehlen. | `6c9dcc6` |
| nach 09:49 | `UEBERSICHT.md` auf Stand 03.12. gebracht, dieses Backlog angelegt | `261b857` |
| nach 09:49 | Eigene Umgebung `deepsea_rl/.venv` (Python 3.12, `requirements.txt`). `../.venv` war beim Pre-commit-Lauf um 09:49 mit Python 3.13 neu angelegt worden, ohne gymnasium, bsuite und simglucose. Geprüft: zwei CartPole-Läufe aus T36 rechnen bitgleich nach, 135 Tests bestehen. Lauf `run_t42.sh` (T42, T43) um 11:16 gestartet. | `8786a49` |

### 03.12., Nacht (00:19 bis 09:37)

**Änderungen am Code**

| Zeit | Änderung | Beleg |
|---|---|---|
| 07:11 | Variante `ens_rainbow`: Basis mit D + P + T + εz | `b6ca254` |
| 06:22 | `suite.py` gibt die IQM-Differenz zur Basis mit Bootstrap-Intervall aus | `99db4b0` |
| 03:41 | `OptimisticSAC`: kein NaN mehr, wenn die Critics genau übereinstimmen (σ hat dort keinen endlichen Gradienten) | `e1012a3` |
| 00:19 | Kombinationen mit anderen RL-Verfahren, jeweils als Einstellung (standardmäßig aus): `target_pessimism`, `eps_repeat_mu` (εz-greedy), `directed="ids"` und `"thompson_ucb"` mit neuen Deciders `action_from_ids` und `action_from_thompson_ucb`, `dueling`, `per_alpha` und `per_sigma` (Prioritized Replay), `noisy`. Dazu `probly_rl/sb3.py` mit `WorldModelBonus` (PPO) und `OptimisticSAC` sowie `sb3_vergleich.py` | `b64737e` |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T41 | Trägt σ in der Priorität etwas bei? (20 Seeds) | Nein: mit gegen ohne σ +0.00 [−0.07, +0.08]. Ohne σ ebenso gesichert besser als die Basis (+0.11 [+0.02, +0.20]), Deep Sea 19/20, LunarLander −6.3 statt −24.6. | T42 | [t41](docs/versuche/2026-12-03_t41.md) |
| T40 | Hält D + T + εz mit 10 % ε-Phase mit 20 Seeds? | +0.09 [−0.00, +0.19], knapp nicht gesichert; schadet nirgends, kein Preis auf LunarLander, MountainCar gesichert (13/20 oben statt 4/20). | D + P + T + εz bleibt vorn | [t40](docs/versuche/2026-12-03_t40.md) |
| T39 | Gilt das auch für einen zweiten, nicht abgestimmten Glukose-Patienten? | Alle vier gleichauf (Basis 434, beste Einstellung 432, DQN 436), nichts gesichert, nichts schadet. | T44 | [glucose_adult1](docs/versuche/2026-12-03_glucose_adult1.md) |
| T38 | σ in der Priorität weglassen; D + T + εz mit 10 % ε-Phase (10 Seeds) | Ohne σ +0.13 statt +0.16, kein Beitrag belegt; D + T + εz mit 10 % ε-Phase +0.16 [+0.04, +0.29] ohne Preis auf LunarLander. | T40, T41 | [runde3](docs/versuche/2026-12-03_runde3.md) |
| T37 | εz-greedy mit μ = 3 statt 2? | Allein besser (LunarLander −9 statt −32), in der Kombination schlechter (+0.07 statt +0.16). | μ = 2 bleibt; I49 | [mu3](docs/versuche/2026-12-03_mu3.md) |
| T36 | Ist D + P + T + εz mit 20 Seeds gesichert besser? | **Ja: IQM 0.59 gegen 0.47, +0.11 [+0.03, +0.21]**, schadet nirgends. Gewinn vor allem MountainCar (17/20 oben statt 4/20) und Deep Sea (18/20 statt 15/20); Preis auf LunarLander (−24.6 statt −3.6). Glukose-Vorsprung aus T29/T30 war Zufall. DQN −0.25. | `ens_rainbow` | [20seeds](docs/versuche/2026-12-03_20seeds.md) |
| T35 | Was hilft auf Deep Sea 15×15? (30 Seeds) | Dueling 29/30 gegen 22/30 (p = 0.026); beste Einstellung mit 10 % ε-Phase ebenso und am schnellsten (12k statt 15k Schritte). | Skalierung T12 | [deepsea30](docs/versuche/2026-12-03_deepsea30.md) |
| T34 | Welche Bausteine sind nötig, und braucht es probly dafür? | Ohne probly bringen dieselben Bausteine DQN nur auf IQM 0.31 (mit probly 0.60), Deep Sea 0/10. Ohne Prioritized Replay gleicher Gesamtwert (0.60), Deep Sea 10/10. | T43 | [ablation](docs/versuche/2026-12-03_ablation.md) |
| T33 | Halten die SB3-Ergebnisse mit 10 Seeds? | PPO + Weltmodell-Bonus löst Deep Sea 10×10 in 9/10 statt 2/10, OAC erreicht auf MountainCarContinuous in 8/10 statt 0/10 das Ziel (beide p < 0.001). 5 Critics nicht besser als 2 (p = 0.35). PPO scheitert auf MountainCar auch mit β = 1. | I47, I48 | [sb3](docs/versuche/2026-12-03_sb3.md) |
| T32 | Feineinstellung: Pessimismus α = 0.1, 0.2; μ = 1.5; IDS λ = 0.03, 0.3 | Pessimismus schadet auch schwach (abgeschlossen); μ = 1.5 schadet auf LunarLander; IDS robust gegen λ, auf Deep Sea schwächer als UCB. | – | [feineinstellung](docs/versuche/2026-12-03_feineinstellung.md) |
| T31 | Bringen die Bausteine zusammen mehr? | Ohne εz-greedy kein Gewinn (IQM 0.42). D + P + T + εz beste Einstellung bisher: 0.60 [0.52, 0.66] gegen 0.43, MountainCar 9/10 oben (p = 0.004), schadet nirgends. | T34, T36 | [bausteine_zusammen](docs/versuche/2026-12-03_bausteine_zusammen.md) |
| T30 | Halten die Einzelbausteine mit 10 Seeds? | Dueling, εz-greedy, Thompson + UCB, Prioritized Replay, 10 % ε-Phase schaden nirgends, IQM 0.52 bis 0.56 gegen 0.43 (Intervalle überlappen). Gesichert: εz-greedy und 10 % ε-Phase auf MountainCar. | T31 | [bestaetigung](docs/versuche/2026-12-03_bestaetigung.md) |
| T29 | Welche Verfahren lassen sich mit probly-UCB kombinieren? (5 Seeds) | Sechs von acht schaden nirgends; vorn Dueling (0.52), εz-greedy und Thompson + UCB (0.48), Prioritized Replay mit σ (0.46) gegen 0.39. Pessimistisches Target und IDS ohne ε-Phase schaden, NoisyNets bringen DQN nichts. SB3: PPO + Bonus 5/5 statt 1/5 auf Deep Sea, OAC 4/5 statt 0/5 auf MountainCarContinuous. | T30 bis T33 | [kombinationen](docs/versuche/2026-12-03_kombinationen.md), [sb3](docs/versuche/2026-12-03_sb3.md) |
| T15 | Wie lang soll die ε-Phase sein? (10, 20, 30, 50 %) | Keine Länge schadet; 10 % hat den höchsten Gesamtwert (0.47 gegen 0.39), nicht gesichert. | T30 | [laenge_epsilon_phase](docs/versuche/2026-12-02_laenge_epsilon_phase.md) |

### 02.12.

**Änderungen am Code**

| Zeit | Änderung | Beleg |
|---|---|---|
| 19:40 | Einstellung `ucb_scale` (`sigma`, `gap`): β normalisieren | `ec81133` |
| 19:14 | `suite.py` nachgeschärft: mehr Seeds für Glukose und LunarLander (`SEEDS_PER_ENV`), „schadet“ nur mit Mann-Whitney-Test (T28) | `8c1a334` |
| 15:56 | Testreihe `suite.py`: sechs Umgebungen, normierte Returns, IQM mit Bootstrap-Intervall, Zeile „schadet nirgends“ (T24) | `324d624` |
| 15:45 | Subensemble mit mitlernendem Rumpf (`train_backbone`) und Prior je Kopf, Variante `sub_switch_prior` (T3) | `fe4ca2f` |
| 15:06 | Einstellung `n_step_frac` (n-Schritt nur in der ε-Phase), Variante `ens_eps_prior` | `8061c59` |
| 13:30 | Einstellungen `target_bonus` (mit `target_bonus_clip`, `target_bonus_decay`) und `n_step` | `21a4a40` |
| 09:19 bis 13:55 | Dokumentation: Ziel im README, `TODO.md`, `IDEEN.md`, `UEBERSICHT.md`, Ergebnisseite, Versuchsprotokolle | `dfe0873` bis `308a97d` |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T25 | Passt mit normalisiertem β eine Einstellung für alle Umgebungen? | Nein, kein β passt für Deep Sea und CartPole zugleich. Negatives Ergebnis, die ε-Phase bleibt der robuste Weg. | T15 | [beta_normalisieren](docs/versuche/2026-12-02_beta_normalisieren.md) |
| T24, T28 | Ausgangslage auf der Testreihe (5 Varianten) | Basis insgesamt vorn (IQM 0.39 gegen DQN 0.28) und schadet nirgends; UCB ohne ε-Phase schadet auf CartPole und LunarLander. | Testreihe für alle weiteren Tests | [testreihe_ausgangslage](docs/versuche/2026-12-02_testreihe_ausgangslage.md) |
| T4 | Braucht es ε → UCB, oder reicht UCB oder ε-greedy mit Prior? (30 Seeds) | 10×10: ε → UCB 30/30, UCB 26/30, ε-greedy 26/30 (p = 0.11); 15×15: 22, 22, 20 von 30. Der Prior trägt den Großteil, UCB findet schneller. | – | [ucb_oder_prior](docs/versuche/2026-12-02_ucb_oder_prior.md) |
| T3 | Subensemble mit mitlernendem Rumpf statt Ensemble? | 7/10 (K = 5) und 8/10 (K = 3) statt 10/10, nicht signifikant; σ fällt in der zweiten Hälfte auf ein Viertel. | I40 | [subensemble](docs/versuche/2026-12-02_subensemble.md) |
| T22, T23 | Blick in die Zukunft: Unsicherheit ins Lernziel, n-Schritt-Returns (drei Runden) | Keine Einstellung besser; großer Bonus schadet, kleiner ist neutral. Abgeschlossen als negatives Ergebnis. Nebenbei: ε-greedy + Prior fast so gut wie ε → UCB + Prior. | T4 | [blick_in_die_zukunft](docs/versuche/2026-12-02_blick_in_die_zukunft.md) |

### Bis 01.12.

**Änderungen am Code:** DQN mit probly-Ensemble, UCB und Wechsel ε → UCB; Randomized Prior Functions;
gewichtete Bellman-Updates (SUNRISE) als Option; Blueprint `probly_rl` mit Adaptern für Ensemble,
MC-Dropout und Subensemble; Regeln zur Aktionswahl im probly-Stil (`probly_contrib/decider_action`);
auf die probly-Version dieses Forks umgestellt, Ergebnisse bitgleich (`64541da`).

**Tests und Ergebnisse**

| Versuch | Ergebnis | Rohdaten |
|---|---|---|
| Unsicherheitsquelle austauschen (01.12.) | MC-Dropout 8/30 und 1/30, Ensemble + Prior 30/30 auf 10×10 | `results/agents/unsicherheit/` |
| Glukose, erster Test | Im Mittel gleichauf mit DQN, am stabilsten, sicherer als Bootstrapped DQN + Prior | `results/agents/glucose_short/` |
| Gleiche Rechenzeit | DQN mit 6× Rechenzeit holt nicht auf; der Vorsprung kommt von der Exploration | `results/agents/gleiche_rechenzeit/` |
| Gleiche Schritte, mit Prior | ε → UCB + Prior 30/30 und 22/30, Bootstrapped DQN + Prior 22/30 und 18/30 | `results/agents/deepsea10/`, `deepsea15/` |
| Randomized Prior Functions | 15×15 von 7/30 auf 22/30 | – |
| Gewichtete Bellman-Updates (SUNRISE) | Hilft beiden Verfahren etwas, am Abstand ändert sich nichts | `results/agents/*_weighted/` |
| Proof of Concept | ε → UCB löst 10×10 in 10/10, 15×15 nur 1/10 | `results/poc/` |

Ein Fund in probly nebenbei: Die Varianzzerlegung ignoriert Gewichte, Issue-Entwurf in
`docs/probly_beitrag/issue_weighted_variance.md` (T6).

## Pflege

Nach jedem Test eine Zeile unter „Tests und Ergebnisse“ am jeweiligen Tag, nach jeder Code-Änderung
eine Zeile unter „Änderungen“. Danach „Stand in Kürze“ und „Nächste Schritte“ prüfen: Schritte, die ein
Ergebnis überholt hat, streichen oder nach „Abgeschlossen“ verschieben.
