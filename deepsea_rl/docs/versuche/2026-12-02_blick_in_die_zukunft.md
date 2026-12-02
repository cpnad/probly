# Versuch 2026-12-02: Blick in die Zukunft

**Kurz:** Zwei Zusätze sollen dem DQN-Baustein helfen, über den nächsten Schritt hinaus zu erkunden.
In der ersten Form machen beide den Agenten **schlechter**. n-Schritt-Returns finden das Ziel zwar
schneller, der Agent bleibt aber seltener darauf. Die Folgeversuche (zweite Runde, unten) zu den drei
vermuteten Gründen bringen keine Einstellung über die Basis. Der Bonus schadet auch ohne UCB. Ein kleiner
Bonus (dritte Runde) schadet kaum noch, hilft aber auch nicht. **Ergebnis: T22 und T23 als negatives
Ergebnis abgeschlossen.**

Gehört zu: Todos T22, T23 in [`TODO.md`](../../TODO.md), Ideen I13, I14 in [`IDEEN.md`](../../IDEEN.md).

## Frage

UCB wählt argmax(Q̄ + β·σ) und schaut damit nur einen Schritt weit. Ob zehn Felder weiter noch viel
Unbekanntes liegt, sieht der Agent nicht. Hilft es, die Unsicherheit in die Zukunft zu tragen?

## Was eingebaut wurde

Beides als Einstellung, standardmäßig aus. Mit den Standardwerten sind alle früheren Ergebnisse
bitgleich (geprüft: 10 Läufe Deep Sea, 3 Läufe CartPole).

**1. Unsicherheit ins Target** (`target_bonus` = κ, `target_bonus_clip`, `target_bonus_decay`)

    y = r + min(κ·σ(s, a), clip) + γ·Q(s′)

- σ(s, a) ist die Uneinigkeit der Target-Mitglieder für die ausgeführte Aktion.
- Weil der Bonus Teil des gelernten Werts ist, wandert er über die Bellman-Updates zurück. Der Agent
  lernt so Q⁺: wie viel Unbekanntes eine Aktion in Zukunft erschließt.
- κ fällt linear auf 0, über den Anteil `target_bonus_decay` des Budgets (Standard 1.0 = ganzes Budget).
- Code: `probly_rl/adapters/ensemble.py` (`EnsembleAdapter.loss`), `probly_rl/agent.py` (`bonus_now`).
  Nur für Ensemble und Subensemble; Dropout lehnt es ab.

**2. n-Schritt-Returns** (`n_step`)

    y = r₀ + γ·r₁ + … + γⁿ⁻¹·rₙ₋₁ + γⁿ·Q(sₙ)

- Übergänge werden gesammelt und erst mit ihrem n-Schritt-Return in den Puffer geschrieben, mit eigenem
  Abzinsungsfaktor γᵐ je Übergang. Am Episodenende bekommen die restlichen Übergänge kürzere Returns.
- Code: `probly_rl/agent.py` (`_flush_one`, `learn`), `probly_rl/replay.py` (`discount`).

## Aufbau

- Variante: `ens_switch_prior` (Ensemble, K = 5, Prior 3, erst 30 % ε-greedy, dann UCB mit β = 2).
- Deep Sea 10×10 mit 10.000 Schritten, 15×15 mit 30.000 Schritten, Seeds 0 bis 9.
- Vergleich: dieselbe Variante ohne Zusatz, dieselben Seeds (aus `results/agents/deepsea10` und
  `deepsea15`; der Code ist mit Standardwerten bitgleich, die Läufe sind also direkt vergleichbar).
- Zusatzwerte: `target_bonus_clip = 1.0`, `target_bonus_decay = 1.0`.
- Kontrolle: CartPole und Acrobot, Budget `short`, Seeds 0 bis 2, ohne und mit κ = 1, n = 3.
- „Gelöst“ = Return ohne Zufall am Ende über 0.5. „Gelöst ab“ = erster Messpunkt über 0.5.
  „Erstes Ziel“ = erste Trainingsepisode mit Belohnung.
- Nachrechnen im Ordner `deepsea_rl`: `sh run_zukunft.sh` (etwa 25 Minuten auf 10 Kernen).
  Ergebnisse in `results/zukunft/`.

## Ergebnisse

### Deep Sea

| Einstellung | 10×10 gelöst | gelöst ab (Median) | erstes Ziel (Median) | Zeit | 15×15 gelöst | gelöst ab (Median) | erstes Ziel (Median) | Zeit |
|---|---|---|---|---|---|---|---|---|
| **ohne (Basis)** | **10/10** | 4.500 | 2.395 | 23 s | **8/10** | 15.000 | 10.830 | 91 s |
| κ = 0.5 | 9/10 | 5.000 | 3.985 | 28 s | 6/10 | 15.000 | 10.035 | 111 s |
| κ = 1 | 9/10 | 4.000 | 2.625 | 35 s | 6/10 | 18.000 | 10.987 | 134 s |
| κ = 2 | 8/10 | 5.500 | 2.515 | 39 s | 2/10 | 18.000 | 14.145 | 141 s |
| n = 3 | 5/10 | 3.000 | **1.440** | 38 s | 2/10 | 21.000 | 18.540 | 141 s |
| κ = 1 und n = 3 | 7/10 | 3.000 | 1.590 | 47 s | 5/10 | **12.000** | **9.480** | 146 s |

### Kontrolle (κ = 1 und n = 3, Return ohne Zufall am Ende)

| Umgebung | ohne, je Seed | Mittel | mit, je Seed | Mittel |
|---|---|---|---|---|
| CartPole | 119.7, 189.3, 192.0 | 167.0 | 70.7, 124.7, 82.7 | 92.7 |
| Acrobot | −77.3, −98.3, −88.0 | −87.9 | −93.3, −74.0, −98.7 | −88.7 |

## Was man daraus ablesen kann

- **In dieser Form schlechter als ohne.** κ = 0.5 und 1 liegen knapp darunter; mit 10 Seeds ist das
  nicht signifikant. κ = 2 und n = 3 sind deutlich schlechter.
- **n-Schritt verbessert das Finden, nicht das Behalten.** Das erste Ziel kommt auf 10×10 fast doppelt
  so früh, gelöst ist danach aber nur die Hälfte der Seeds.
- **Wenn es klappt, klappt es schneller.** Mit κ = 1 und n = 3 sind die gelösten 15×15-Seeds im Median
  bei 12.000 statt 15.000 Schritten gelöst, nur sind es weniger.
- **Außerhalb von Deep Sea:** Acrobot unverändert, CartPole schlechter. Mit 3 Seeds ein Hinweis, kein
  Beweis.
- **Kosten:** 20 bis 60 % mehr Rechenzeit, vor allem durch den zusätzlichen Durchlauf des Targets.

## Vermutete Gründe

1. **κ fällt zu langsam.** κ erreicht 0 erst im letzten Schritt. Bis dahin lernt der Agent optimistische
   Werte, und auch die gierige Bewertung läuft darauf. Er steuert dann eher Unbekanntes an als das Ziel.
2. **Doppelter Optimismus.** UCB nutzt σ schon in der Aktionswahl; der Bonus im Target kommt obendrauf.
3. **n-Schritt mischt die Exploration ein.** Der Return über 3 Schritte enthält die späteren ε- oder
   UCB-Aktionen. Auf Deep Sea reicht ein falscher Schritt nach dem richtigen Weg, damit der ganze Weg
   schlecht aussieht. Bekannte Schwäche von n-Schritt-Returns ohne Importance-Sampling-Korrektur.

## Nächste Versuche

| Vermutung | Versuch | Einstellung |
|---|---|---|
| 1 | κ nach der Hälfte des Budgets bei 0 | `--target-bonus 1.0 --target-bonus-decay 0.5` |
| 2 | Bonus ohne UCB, nur ε-greedy | Variante mit `explore="eps"` und Prior |
| 3 | kürzere Returns | `--n-step 2` |
| 3 | n-Schritt nur während der ε-Phase | neue Einstellung nötig |

Danach erst 30 Seeds, und nur für die Einstellung, die gegen die Basis vorn liegt. Und wie besprochen:
nicht nur auf Deep Sea, sondern auf der Testreihe (T24).

## Folgeversuche (zweite Runde, 02.12.)

Neu eingebaut, beides standardmäßig aus (mit Standardwerten bitgleich, geprüft an 2 Läufen Deep Sea):

- `n_step_frac`: Anteil des Budgets mit n-Schritt-Returns, danach Einschritt-Returns. Übergänge, die
  beim Wechsel noch warten, bekommen kürzere Returns. Code: `probly_rl/agent.py` (`learn`).
- Variante `ens_eps_prior`: Ensemble + Prior, nur ε-greedy auf Q̄, ohne UCB (`agents.py`).

Aufbau wie oben (Seeds 0 bis 9, 10.000 und 30.000 Schritte). Nachrechnen: `sh run_zukunft2.sh`
(etwa 25 Minuten auf 10 Kernen).

| Vermutung | Einstellung | 10×10 gelöst | gelöst ab | erstes Ziel | Zeit | 15×15 gelöst | gelöst ab | erstes Ziel | Zeit |
|---|---|---|---|---|---|---|---|---|---|
| | **Basis `ens_switch_prior`** | **10/10** | 4.500 | 2.395 | 23 s | **8/10** | 15.000 | 10.830 | 91 s |
| 1 | κ = 1, bei 0 nach halbem Budget | 8/10 | 4.000 | 2.635 | 25 s | 3/10 | 12.000 | 8.130 | 96 s |
| 3 | n = 2 | 9/10 | 4.000 | 3.060 | 33 s | 4/10 | 15.000 | 11.640 | 119 s |
| 3 | n = 3 nur in der ε-Phase (`n_step_frac 0.3`) | 6/10 | 3.000 | 2.950 | 38 s | 8/10 | 18.000 | 13.755 | 129 s |
| | **Basis `ens_eps_prior`** (ohne UCB) | 9/10 | 4.000 | 2.350 | 25 s | 8/10 | 21.000 | 15.315 | 91 s |
| 2 | `ens_eps_prior`, κ = 1 | 8/10 | 4.000 | 2.620 | 31 s | 2/10 | 13.500 | 10.012 | 112 s |

Fisher-Test gegen die jeweilige Basis (zweiseitig, 10 gegen 10 Seeds): einzig signifikant ist
`ens_eps_prior` mit κ = 1 auf 15×15 (2/10 gegen 8/10, p = 0.023). Knapp daneben: κ mit Abklingen 0.5
auf 15×15 (p = 0.07) und n = 3 in der ε-Phase auf 10×10 (p = 0.09). Alles andere p > 0.15.

**Was man daraus ablesen kann**

- **Vermutung 1 (κ fällt zu langsam) bestätigt sich nicht.** Schnelleres Abklingen hilft nicht, auf
  15×15 eher schlechter (3/10). Wie in der ersten Runde: Wenn es klappt, dann früher (gelöst ab 12.000).
- **Vermutung 2 (doppelter Optimismus) bestätigt sich nicht.** Ohne UCB schadet der Bonus sogar am
  deutlichsten (8/10 → 2/10 auf 15×15). Das Problem liegt also im Bonus selbst, nicht im Zusammenspiel.
- **Vermutung 3 (n-Schritt mischt Exploration ein) nur zum Teil.** n = 3 nur in der ε-Phase hält
  15×15 auf Basisniveau (8/10, statt 2/10 mit n = 3 durchgehend), ist auf 10×10 aber schlechter (6/10).
  n = 2 liegt dazwischen. Ein klarer Gewinn ist keine der Einstellungen.
- **Nebenbefund: ε-greedy + Prior ist fast so gut wie ε → UCB + Prior** (9/10 und 8/10 gegen 10/10
  und 8/10), nur auf 15×15 später gelöst (Median 21.000 gegen 15.000 Schritte). Mit 10 Seeds ist ein
  Anteil von UCB am Erfolg nicht nachweisbar; der Prior trägt offenbar den Großteil. Das gehört zu
  T4 / I3 und sollte mit 30 Seeds geprüft werden, weil es die Kernaussage des Verfahrens betrifft.

**Neue Vermutung: Der Bonus ist zu groß.** Auf Deep Sea gibt es am Ziel eine Belohnung von 1. Der
Bonus ist je Schritt bis `target_bonus_clip = 1.0` groß, über N Schritte aufsummiert also bis N. Der
gelernte Wert wird damit vom Bonus bestimmt, nicht vom Ziel; die gierige Bewertung läuft dann auf
„Unbekanntes“ statt auf das Ziel. Dazu passt, dass größeres κ stärker schadet (Runde 1) und dass der
Effekt auf 15×15 (längerer Weg, mehr aufsummierter Bonus) größer ist.

**Nächste Versuche**

| Versuch | Einstellung |
|---|---|
| Bonus klein gegen das Ziel halten | `--target-bonus 0.1 --target-bonus-clip 0.1` (Summe über den Weg unter 1.5) |
| Bonus nur auf die Aktionswahl, gelernt in eigenem Kopf | Q und Q⁺ getrennt lernen, gierig nur auf Q bewerten (neue Einstellung) |
| UCB gegen ε-greedy, beide mit Prior | `ens_switch_prior` gegen `ens_eps_prior`, 30 Seeds (siehe T4) |

Bringt der kleine Bonus nichts, T22 und T23 als negatives Ergebnis abschließen und auf der Testreihe
(T24) weitermachen.

## Dritte Runde: kleiner Bonus (02.12.)

Prüft die neue Vermutung „Bonus zu groß“: κ = 0.1 und `target_bonus_clip = 0.1`, damit der Bonus über
den ganzen Weg (10 bzw. 15 Schritte) unter der Zielbelohnung 1 bleibt. Aufbau wie oben, nachrechnen mit
`sh run_zukunft2.sh` (fertige Läufe werden übersprungen).

| Einstellung | 10×10 gelöst | gelöst ab | erstes Ziel | Zeit | 15×15 gelöst | gelöst ab | erstes Ziel | Zeit |
|---|---|---|---|---|---|---|---|---|
| **Basis `ens_switch_prior`** | **10/10** | 4.500 | 2.395 | 23 s | **8/10** | 15.000 | 10.830 | 91 s |
| κ = 0.1, clip 0.1 | 10/10 | 5.000 | 2.565 | 28 s | 7/10 | 15.000 | 11.085 | 109 s |
| **Basis `ens_eps_prior`** | 9/10 | 4.000 | 2.350 | 25 s | 8/10 | 21.000 | 15.315 | 91 s |
| `ens_eps_prior`, κ = 0.1, clip 0.1 | 8/10 | 4.000 | 2.460 | 34 s | 4/10 | 16.500 | 14.602 | 127 s |

Fisher-Test gegen die jeweilige Basis: nichts signifikant (p = 1.0, außer ε-greedy auf 15×15, p = 0.17).

- **Die Vermutung „Bonus zu groß“ stimmt zum Teil.** Mit kleinem Bonus fällt der Schaden weg
  (UCB-Variante) oder wird kleiner (ε-greedy: 4/10 statt 2/10 mit κ = 1).
- **Ein Nutzen zeigt sich aber nicht.** Kein Lauf ist besser als die Basis, weder beim Lösen noch beim
  ersten Ziel. Der Bonus kostet 20 bis 40 % Rechenzeit.

**Entscheidung:** T22 (Unsicherheit ins Target) und T23 (n-Schritt-Returns) werden als negatives
Ergebnis abgeschlossen. Beide Einstellungen bleiben im Code (standardmäßig aus), damit sie auf der
Testreihe (T24) noch einmal geprüft werden können; auf Deep Sea lohnen weitere Varianten nicht. Offen
bleibt die Idee, Q und Q⁺ in getrennten Köpfen zu lernen und nur auf Q gierig zu bewerten (neu als I40
vormerken, falls gewünscht).

## Für die Arbeit

„Die Unsicherheit einfach in die Zukunft tragen“ funktioniert nicht von selbst. Der naheliegende Weg,
den Bonus ins Lernziel zu nehmen, hat in diesem Aufbau geschadet, und es kommt auf Details wie das
Abklingen von κ und das Zusammenspiel mit UCB an. Auch ein negatives Ergebnis gehört in die Arbeit.
