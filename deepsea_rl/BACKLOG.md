# Backlog

Was sich geändert hat, was getestet wurde, was herauskam und was daraus als Nächstes folgt.
Stand: **03.12., 23:00** (letzter Test T46).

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
  IQM 0.66 zu 0.55, Differenz +0.11 [+0.06, +0.17] über 60 Seeds, schadet in keiner Umgebung (T36, T41,
  T42, T53; Gesamtwert ohne Glukose seit T44). Gesichert besser auf MountainCar (49/60 gegen 17/60 oben),
  auf Deep Sea 55/60 gegen 47/60 gelöst (p = 0.07). Mit 40 Seeds waren es +0.14 [+0.08, +0.21].
- **Keine Auswahl-Verzerrung erkennbar:** Auf den Seeds 20 bis 39, die bei der Auswahl der Bausteine
  nicht beteiligt waren, ist der Gewinn genauso groß (+0.19 [+0.12, +0.27], T42). Auf den Seeds 40 bis 59
  ist er kleiner (+0.06 [−0.02, +0.16], T53), dort lösen beide Deep Sea gleich oft.
- **Gleiches Tuning ändert nichts (T16):** Keine getunte Einstellung auf 40 Seeds gesichert besser als ihre
  Voreinstellung; Standard − DQN bleibt +0.47.
- **Gegen starke Verfahren ohne probly (T54):** Mit denselben Zoo-Einstellungen ist der Standard besser als
  DQN ohne probly: +0.10 [+0.06, +0.16] mit Zoo-Budget und 40 Seeds (gesichert), +0.10 [−0.02, +0.21] mit kurzem Budget
  (40 Seeds); LunarLander schlechter. Die Basis allein bringt dort nichts. Bestes einzelnes Verfahren mit
  kurzem Budget (0.67, PPO 0.53), mit Zoo-Budget gleichauf mit SB3 DQN. Gegen den Spezialisten je Umgebung
  −0.26: PPO auf MountainCar und CartPole, Zählbonus auf Deep Sea gleichauf (38/40). Mit unseren
  DQN-Voreinstellungen sah es deutlicher aus (T34: Bausteine ohne probly IQM 0.31).
- **Jeder Baustein hat seine Aufgabe:** Dueling für Deep Sea (T35; ohne Dueling löst der Standard 15×15
  nur wie die Basis, T47), Prioritized Replay für MountainCar (ohne: 10/20 statt 17/20 oben, T43),
  εz-greedy für den Gesamtgewinn (T31). εz-greedy verzögert auf Deep Sea 10×10 das Finden (T47). Überflüssig ist nur σ in
  der Priorität; mit σ kostet LunarLander gesichert etwas (T41, T42).
- **probly skaliert, DQN nicht:** Auf Deep Sea 20×20 und 25×25 löst DQN 0/40, auch mit fünffachem
  Budget (T12, T48). Standard und Basis lösen 25×25 in 30/40 und 24/40 (T51, nicht gesichert). Mit
  fester ε-Phase wachsen die Schritte bis zur Lösung etwa mit N², bei beiden gleich (T49).
- **Budget:** Auf Deep Sea hilft der Standard vor allem bei knappem Budget: Auf 15×15 löst er schon mit
  15.000 Schritten 34/40, die Basis braucht etwa 45.000 für 35/40 (T46, T50). Auf MountainCar bleibt der
  Vorsprung auch mit doppeltem Budget: 20/20 gegen 10/20 oben (T52).
- **Aktionswahl schlägt Bonus:** Im selben DQN löst UCB Deep Sea 10×10 in 30/30 und 15×15 in 21/30,
  der Weltmodell-Bonus auf die Belohnung nur 11/30 und 5/30 (T7). Der Bonus ist der Weg für PPO und
  SAC, nicht für DQN.
- **Schwachstellen:** Glukose unterscheidet die Einstellungen nicht, der Endwert ist dort vor allem
  Rauschen; sie zählt nur noch für „schadet“ (T44). CartPole und LunarLander liegen gleichauf mit der
  Basis.
- **stable-baselines3:** Weltmodell-Bonus für PPO und Optimistic Actor-Critic für SAC wirken, beide
  mit 10 Seeds gesichert (T33). `WorldModelBonus` hat jetzt auch den Sicherheits-Fallback aus
  `simglucose`, mit dem Regler als Parameter (T7).

## Nächste Schritte

Abgeleitet aus den Ergebnissen unten. Alle Todos stehen auch in [`TODO.md`](TODO.md).

Befehle (im Ordner `deepsea_rl` mit aktiver `.venv`, Setup im [`README.md`](README.md)):

```sh
# Standard als Einstellung (rechnet wie ens_rainbow); so werden die vorhandenen 40 Seeds je Umgebung wiederverwendet
STD="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
python suite.py --report-only --name summary_t44 --basis ens_switch_prior --seeds $(seq 0 39) --setups ens_switch_prior "$STD"
python plot_testreihe.py --seeds $(seq 0 39) --out docs/seite/img/testreihe.png
```

### Bis zur Vorstellung am 21.12.

| # | Schritt | Warum (Ergebnis) | Bezug |
|---|---|---|---|
| 1 | Folie mit dem Endziel und den Belegen | Die Botschaft steht: +0.11 gesichert über 60 Seeds (T53), mit gleichen, extern abgestimmten Einstellungen noch +0.16 gegen DQN ohne probly, aber nicht besser als der Spezialist je Umgebung (T54), auch auf frischen Seeds (T42), probly wirkt auch in PPO und SAC (T33), bei DQN gehört die Unsicherheit in die Aktionswahl (T7). Grundlage: Ergebnisseite (T45). **Entwurf steht** ([6 Folien](https://claude.ai/artifact/YGVgPLiygZ1bM27or2GQm3)); Fragen an die Teilprojekte noch stellen. | T1, T5 |
| 2 | Mit dem Team `simglucose` abstimmen | `WorldModelBonus` deckt jetzt Bonus und Fallback ihres Wrappers ab (T7). Zu klären: Ihr Regler liefert eine Insulinrate, der Fallback erwartet eine Aktion; behalten sie die Gauß-Ausgabe mit aleatorisch und epistemisch getrennt? | T7, I37 |
| 3 | Deciders als PR an probly vorbereiten | Der Prototyp hat jetzt auch IDS und Thompson + UCB; Thompson + UCB ist Teil des Standards. **Branch `decider-action` fertig, nicht gepusht** ([Issue und PR](docs/probly_beitrag/pr_decider_action.md)); Ziel-Repo klären. | T8, I31 |
| 4 | Ablage von `probly_rl` klären | Voraussetzung, damit andere Teilprojekte den neuen Standard nutzen können. **Vorschlag steht** ([Ablage](docs/ablage_probly_rl.md)): eigenes Paket oben im Fork; Team entscheidet. Vorbereitet: `AgentConfig.standard()`, eigene Tests. | T2 |

### Bis zur Abgabe im Februar

| # | Schritt | Warum (Ergebnis) | Bezug |
|---|---|---|---|
| 5 | Gleiches Tuning für alle Varianten (**erledigt 05.12.**: auf 40 Seeds keine getunte Einstellung gesichert besser, Standard − DQN bleibt +0.47, T16) | `ens_rainbow` wurde auf der Testreihe ausgewählt, DQN nicht abgestimmt. Ohne gleiches Budget ist der Vergleich mit DQN angreifbar. Zwischenstand: Die getunte Basis erreicht etwa den ungetunten Standard (0.62 gegen 0.63, 3 Seeds); danach die Besten auf 40 Seeds bestätigen. | T16, I7 |
| 6 | ~~Deep Sea 20×20 und Skalierungskurve mit `ens_rainbow`~~ **erledigt (T12, T48, T49, T51)** | Kurve mit fester ε-Phase steht (`docs/seite/img/skalierung_fest.png`), DQN auch mit 500.000 Schritten bei 0. | T12, I5 |
| 7 | σ mit dem echten Fehler vergleichen | Erklärt, warum Prior und Dueling helfen; Abbildung für die Abgabe. | T11, I9 |
| 8 | OAC: σ aus vielen Critics, Lernziel aus zwei (REDQ) | 5 Critics machen das Lernziel zu pessimistisch (T33, nicht gesichert). | I47 |
| 9 | Weltmodell-Bonus für MountainCar | PPO scheitert dort auch mit β = 1 (T33). | I48 |
| 10 | μ von εz-greedy an σ koppeln | Allein ist μ = 3 besser, in der Kombination μ = 2 (T37). | I49 |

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
| Weltmodell-Bonus für DQN | hilft kaum (6/30 → 11/30, nicht gesichert), mit UCB zusammen nichts | T7 |
| Glukose im Gesamtwert | Endwert vor allem Rauschen; zählt nur noch für „schadet“ | T44 |
| εz-greedy mit μ = 1.5 | schlechter als μ = 2 | T32 |

## Verlauf

Neueste oben. Commits beziehen sich auf den Branch `deepsea`.

### 05.12., Nacht (Nachtlauf 04.12., 20:12 bis 05.12., 11:10)

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T54 (40 Seeds) | Hält das Zoo-Budget mit den Seeds 20 bis 39? | Ja: gleiche Zoo-Einstellungen +0.10 [+0.06, +0.16] (20 Seeds: +0.14); MountainCar, Acrobot, CartPole gesichert besser, LunarLander jetzt gesichert schlechter (p = 0.005) | – | [t54](docs/versuche/2026-12-04_t54.md) |
| T58, T59 | Hilft ein Bandit über β (A)? Helfen größere Voreinstellungen (B, 256×2, Zoo-Werte)? | A: −0.06 auf der Testreihe, −0.26 mit Zoo-Einstellungen (gesichert), wählt meist β = 0 und hilft trotzdem nicht. B: mit 20 Seeds +0.07 nicht gesichert, mit 40 Seeds (08.12.) +0.00 [−0.07, +0.08]; nur Acrobot besser, Deep Sea und CartPole gesichert schlechter, MountainCar 21 statt 34 von 40 oben, LunarLander 14 von 40 abgestürzt. A + B schlecht. probly gegen DQN mit B 0.73 gegen 0.33 | Keine neue Voreinstellung; `auto` wählt B nicht und weist nicht mehr darauf hin; B auch kein Kandidat für T64 Stufe 2 | [t58_t59](docs/versuche/2026-12-07_t58_t59.md) |
| T57 | Hilft ein Sicherheits-Fallback auf LunarLander? Hilft das Bootstrap nach dem Mittel (Atari-Branch)? | Fallback nach σ schadet dem Standard (−0.07 statt 0.46, p = 0.012) und ist nicht besser als Zufall (p = 0.95); DQN mit Regler im Test 0.96. Mittel-Bootstrap: Deep Sea 11 statt 19 von 20 (p = 0.001), MountainCar 4 statt 15 von 20 oben | Voreinstellungen bleiben; Fallback-Schwelle wandert (27.6 % statt 10 %), auf Puffer-Stichprobe umstellen | [t57](docs/versuche/2026-12-07_t57.md) |
| T56 | Schwebt unser Lander auch (wie im LunarLander-Branch)? | Nein, er stürzt ab: Standard mit Zoo-Einstellungen 79 % der späten Trainingsepisoden unter 200 Schritten (ohne probly 37 %); mit unseren Voreinstellungen schweben alle | Fallback auf LunarLander, kleineres β | [t56](docs/versuche/2026-12-07_t56.md) |
| T55 | JAXtari nutzbar? Freeway mit DQN, Basis, Standard | Läuft mit Ersatz-Sprites; alle lernen etwa „immer hoch“, Standard am verlässlichsten (0.98 ± 0.07), nicht gesichert | längeres Budget, schweres Explorationsspiel | [t55](docs/versuche/2026-12-05_t55.md) |
| T54 | Zoo-Budget, später Wechsel, kurzes Budget mit 40 Seeds | Zoo-Budget: gleiche Einstellungen +0.14 [+0.08, +0.23] gesichert, mit unseren Einstellungen gleichauf mit SB3 DQN, Zählbonus Deep Sea 20/20. Später Wechsel hilft LunarLander nicht. 40 Seeds kurz: +0.10 [−0.02, +0.21], Standard bestes einzelnes Verfahren (0.67) | LunarLander-Ursache offen (`mask_prob`, UCB); Zoo-Budget Seeds 20 bis 39 angefangen | [t54](docs/versuche/2026-12-04_t54.md) |
| T16 | Ändert gleiches Tuning den Vergleich? | Beste der 30 Versuche auf 40 Seeds: DQN −0.06 (gesichert schlechter), Basis +0.03, Standard +0.04 gegen die Voreinstellungen; Standard − DQN bleibt +0.47. Getunter Standard: CartPole und LunarLander besser, Acrobot schadet | Voreinstellungen bleiben; Suche mit 3 Seeds je Versuch wählt vor allem Rauschen | [t16](docs/versuche/2026-12-05_t16.md) |

### 04.12., Abend

**Änderungen**

| Zeit | Änderung | Beleg |
|---|---|---|
| 18:00 | `ohne_probly.py`: SB3 DQN und PPO mit Zoo-Einstellungen, Zählbonus, unsere Agenten mit Zoo-Einstellungen; `run_nacht_0512.sh` | `2a80329` |
| 20:30 | UEBERSICHT, README, BACKLOG, Ergebnisseite, Team-Seite, Dokument fürs Treffen und Folien-Entwurf ehrlich nach T54: probly hilft auch auf guten Einstellungen, schlägt aber nicht den Spezialisten je Umgebung. Dazu der Vergleich der RL-Branches (`docs/seite/branches_vergleich.html`) | dieser Commit |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T54 | Bringt probly etwas gegen die besten Verfahren ohne probly? | Gleiche Zoo-Einstellungen: Standard +0.16 [+0.00, +0.30] gegen DQN (3 von 4 Umgebungen besser, LunarLander schlechter), Basis −0.14. Standard bestes einzelnes Verfahren (0.67, PPO 0.55, SB3 DQN 0.39), aber −0.27 hinter dem Spezialisten je Umgebung; Zählbonus löst Deep Sea 18/20 (Standard 19/20). Unser DQN = SB3 DQN | Zoo-Budget in der Nacht; LunarLander, PPO + probly, Umgebung ohne Zählen | [t54](docs/versuche/2026-12-04_t54.md) |

### 04.12., Nacht und Vormittag (Nachtlauf 23:05 bis 10:19)

**Änderungen**

| Zeit | Änderung | Beleg |
|---|---|---|
| 00:30 | `plot_skalierung.py` mit `--name` und `--wechsel` für die feste ε-Phase | `d4a3a90` |
| 06:10 | Abbildungen der Skalierung: Achse in Schritten, Beschriftungen überlappen nicht mehr | `02296eb` |
| 10:30 | UEBERSICHT, README, IDEEN, dieses Backlog und die Ergebnisseite auf Stand 04.12. | dieser Commit |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T16 | Gleiches Tuning für DQN, Basis, Standard (Zwischenstand) | 15 von 30 Versuchen: DQN bester 0.35 (Voreinstellung 0.27), Basis 0.62 (0.41), Standard 0.73 (0.63); 3 Seeds je Versuch, verrauscht | weiter in den nächsten Nächten, dann auf 40 Seeds bestätigen (alle 30 fertig 04.12., 22:35: DQN 0.38, Basis 0.63, Standard 0.76; Bestätigung läuft) | `results/tuning/summary_t16.txt` |
| T53 | Hält die Kernzahl mit 60 Seeds? | **+0.11 [+0.06, +0.17]**, schadet nirgends; auf Seeds 40 bis 59 allein +0.06 [−0.02, +0.16]. MountainCar in jedem Block vorn (49/60 gegen 17/60) | Kernzahl ab jetzt mit 60 Seeds | [t53](docs/versuche/2026-12-04_t53.md) |
| T52 | Holt die Basis auf MountainCar mit doppeltem Budget auf? | Nein: Standard 20/20 oben, Basis 10/20 (mit 50.000 Schritten 15 gegen 4) | Vorsprung auf MountainCar ist nicht nur Tempo | [t52](docs/versuche/2026-12-04_t52.md) |
| T51 | 25×25 mit 40 Seeds | Standard 30/40, Basis 24/40 (p = 0.23); beide Hälften 15 gegen 12 | stabil, nicht gesichert; nicht weiter verfolgen | [t51](docs/versuche/2026-12-04_t51.md) |
| T50 | Budget-Kurve 15×15 mit 40 Seeds | Standard 34, 38, 37, 37; Basis 28, 30, 35, 33 von 40 (15.000 bis 60.000 Schritte) | bestätigt T46 | [t50](docs/versuche/2026-12-04_t50.md) |
| T49 | Skalierung mit fester ε-Phase (5.000 Schritte), 30 Seeds | Hälfte gelöst nach 6.000, 15.000, 25.000, 67.500 Schritten (etwa N²), beide gleich schnell; Standard 107/120, Basis 98/120 (p = 0.14) | Abbildung `skalierung_fest.png` für „wie schnell?“ | [t49](docs/versuche/2026-12-04_t49.md) |
| T48 | DQN auf 20×20 mit 500.000 Schritten | 0/20, keine Bewertung erreicht je das Ziel | Abstand liegt nicht am Budget | [t48](docs/versuche/2026-12-04_t48.md) |
| T47 | Welcher Baustein trägt den Standard auf Deep Sea? | 15×15: ohne Dueling 15/20 (wie die Basis) statt 19/20; 10×10: ohne εz-greedy erste Lösung nach 4.500 statt 9.000 Schritten | Dueling trägt Deep Sea; εz-greedy kostet auf kleinen Gittern Zeit | [t47](docs/versuche/2026-12-04_t47.md) |

### 03.12., Abend (16:00 bis 23:00)

**Änderungen**

| Zeit | Änderung | Beleg |
|---|---|---|
| 18:30 | Aktions-Decider für probly: Branch `decider-action` auf `main` mit `probly.decider.action` (NumPy, torch über `delayed_register`), Tests nach Backend, Literatur, CHANGELOG; Pre-commit grün, ganze Testsuite besteht (5472). Nicht gepusht. Issue- und PR-Text in `docs/probly_beitrag/pr_decider_action.md` (T8) | `2300f11` (Branch `decider-action`) |
| 18:40 | Vorschlag zur Ablage von `probly_rl` (`docs/ablage_probly_rl.md`); geprüft, dass `probly_rl` ohne den Rest von `deepsea_rl` läuft (T2) | `ae0e92e` |
| 19:00 | Folien-Entwurf für den 21.12.: Endziel, Belege, Testreihe, Aussagekraft, Fragen an die Teilprojekte ([Artefakt](https://claude.ai/artifact/YGVgPLiygZ1bM27or2GQm3)) (T1, T5) | – |
| 19:30 | `AgentConfig.standard()` und `STANDARD_SETTINGS` in `probly_rl`; `ens_rainbow` nutzt sie (bitgleich, CartPole und Deep Sea geprüft); `tests/test_probly_rl_standalone.py`: `probly_rl` ohne den Rest von `deepsea_rl` (T2) | `d7368b8` |
| 19:40 | `deepsea25` in `envs.py`, `run_t12.sh` gestartet: Skalierung Deep Sea 10 bis 25 (T12) | `d7368b8` |
| 20:00 | `plot_skalierung.py`: Bericht und Abbildung für T12 | `cffc647` |
| 23:05 | `tuning.py` (T16, fortsetzbare Zufallssuche) und Nachtlauf `run_nacht_0412.sh` (T47 bis T53, danach T16) gestartet | `c3a78c7` |
| 22:25 | `run_budget15.sh`: Budget-Kurve auf 15×15 (T46); T7-Protokoll korrigiert (Testreihe nutzt auf 15×15 30.000 Schritte, nicht 15.000) | `6b7a7c5` |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T12 | Wie skalieren Standard, Basis und DQN mit der Größe von Deep Sea? (N = 10 bis 25, langes Budget, 20 Seeds) | **probly skaliert, DQN nicht:** DQN 9, 1, 0, 0 von 20; Standard 19, 18, 17, 15; Basis 20, 16, 18, 12. Standard gegen Basis nirgends gesichert (gesamt 69/80 gegen 66/80, p = 0.66). Gefunden wird nach dem Wechsel zu UCB; der Standard kostet 40 bis 55 % mehr Rechenzeit. | Abbildung für die Abgabe; T46 | [t12](docs/versuche/2026-12-03_t12.md) |
| T46 | Verschwindet der Vorsprung des Standards mit mehr Schritten? (15×15, 15.000 bis 60.000 Schritte, 20 Seeds) | Er schrumpft: Standard 17, 19, 18, 18 von 20; Basis 13, 15, 17, 16. Einzeln nicht gesichert. | Standard als stichprobeneffizienter formulieren, nicht als häufiger erfolgreich | [t46](docs/versuche/2026-12-03_t46.md) |

### 03.12., Nachmittag (14:00 bis 15:30)

**Änderungen am Code**

| Zeit | Änderung | Beleg |
|---|---|---|
| 14:30 | `suite.py`: `Reference.in_total`, Glukose nur noch für „schadet“, nicht im Gesamtwert; `--alle-im-gesamtwert` rechnet wie bisher (alter Bericht bitgleich), Test dazu | dieser Commit |
| 14:45 | `WorldModelBonus`: Sicherheits-Fallback aus `simglucose` (`fallback`, `fallback_quantile`, `fallback_threshold`, `fallback_penalty`) und Bewertungsmodus (`training`); ohne Fallback bitgleich (T33-Lauf nachgerechnet), Test dazu | dieser Commit |
| 14:50 | `bonus_oder_ucb.py` und `run_t7.sh` für T7; `plot_testreihe.py` für die Ergebnisseite | dieser Commit |
| 15:30 | Ergebnisseite `docs/seite/index.html` auf Stand 03.12. (T45) | dieser Commit |

**Tests und Ergebnisse**

| Test | Frage | Ergebnis | Folge | Protokoll |
|---|---|---|---|---|
| T7 | Wirkt die Unsicherheit besser in der Aktionswahl oder als Bonus auf die Belohnung? (Deep Sea, 30 Seeds) | **Aktionswahl:** UCB 30/30 (10×10) und 21/30 (15×15), DQN + Bonus 11/30 und 5/30 (p < 0.001). Der Bonus hilft DQN etwas (nicht gesichert), mit UCB zusammen nichts. | Bonus für PPO und SAC, UCB für DQN; Abstimmung mit `simglucose` | [t7](docs/versuche/2026-12-03_t7.md) |
| T44 | Wie verrauscht ist Glukose in der Testreihe? (keine neuen Läufe) | Vor allem Rauschen: Rangkorrelation zweier Bewertungen desselben Laufs 0.02; mit weniger Rauschen Basis und Standard gleichauf. Standard ohne Glukose im Gesamtwert +0.14 [+0.08, +0.21]. | Glukose nur für „schadet“ | [t44](docs/versuche/2026-12-03_t44.md) |

### 03.12., Nachmittag (Lauf 11:16 bis 14:00)

**Änderungen am Code**

| Zeit | Änderung | Beleg |
|---|---|---|
| 14:00 | `ens_rainbow` ohne σ in der Priorität (`per_sigma=0`), Test angepasst | `c52cdba` |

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
