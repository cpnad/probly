# Versuch 2026-12-02: Blick in die Zukunft

**Kurz:** Zwei Zusätze sollen dem DQN-Baustein helfen, über den nächsten Schritt hinaus zu erkunden.
In der ersten Form machen beide den Agenten **schlechter**. n-Schritt-Returns finden das Ziel zwar
schneller, der Agent bleibt aber seltener darauf. Folgeversuche stehen unten.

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

## Für die Arbeit

„Die Unsicherheit einfach in die Zukunft tragen“ funktioniert nicht von selbst. Der naheliegende Weg,
den Bonus ins Lernziel zu nehmen, hat in diesem Aufbau geschadet, und es kommt auf Details wie das
Abklingen von κ und das Zusammenspiel mit UCB an. Auch ein negatives Ergebnis gehört in die Arbeit.
