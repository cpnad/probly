# Versuch 2026-12-03: Zweiter Glukose-Patient (T39)

**Kurz:** Auf einem Patienten, für den nichts abgestimmt wurde (`glucose-adult1`), liegen alle vier
Verfahren gleichauf. **Kein Unterschied ist gesichert, keines schadet.** Basis 434.0, beste Einstellung
D + P + T + εz 432.2, D + T + εz 425.6, DQN 436.1. Alle liegen deutlich über der festen Grundrate
(408), aber weit unter dem Ideal (480). Die Rainbow-Bausteine bringen auf Glukose also nichts, und
das Ensemble verliert gegenüber DQN auch nichts.

Gehört zu: Todo T39 in [`TODO.md`](../../TODO.md). Anlass: Glukose war bisher nur ein Patient
(`glucose-adolescent1`), und dort waren Gewinne mit 10 Seeds Zufall ([20 Seeds](2026-12-03_20seeds.md)).

## Aufbau

- Umgebung `glucose-adult1` aus simglucose, sonst wie `glucose-adolescent1` in der Testreihe.
- Referenzen für die Normierung: unten die feste Grundrate (1.0×, Return 408.0, neu in
  `results/suite/short/referenzen.json`), oben 480 (jeder Schritt ohne Risiko).
- Basis `ens_switch_prior`, D + P + T + εz, D + T + εz und DQN, Seeds 0 bis 9.
- Nachrechnen im Ordner `deepsea_rl` (Teil T39 von `run_morgen2.sh`):
  ```sh
  BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"
  DTE="ens_switch_prior:dueling=1,directed=thompson_ucb,eps_repeat_mu=2.0"
  python suite.py --name summary_adult1 --basis ens_switch_prior --envs glucose-adult1 --seeds $(seq 0 9) \
    --setups ens_switch_prior "$BEST" "$DTE" dqn
  ```
  Bericht: `results/suite/short/summary_adult1.txt` (und `.json`).

## Ergebnisse

| Einstellung | Return Mittel | schlechtester Seed | normiert | IQM Ende | IQM-Differenz zur Basis |
|---|---|---|---|---|---|
| **Basis ε → UCB + Prior** | 434.0 | **414** | 0.36 ± 0.17 | 0.38 | |
| D + P + T + εz | 432.2 | 407 | 0.34 ± 0.17 | 0.33 | −0.04 [−0.21, +0.15] |
| D + T + εz | 425.6 | 387 | 0.24 ± 0.32 | 0.24 | −0.14 [−0.39, +0.13] (Verdacht, p = 0.17) |
| *DQN* | **436.1** | 392 | 0.39 ± 0.26 | 0.48 | +0.10 [−0.17, +0.27] |

## Was man daraus ablesen kann

- **Auf Glukose gibt es wenig zu erkunden.** Die Belohnung ist dicht, und die Grundrate ist schon
  nah an gut. Die Bausteine für schwierige Erkundung haben hier nichts zu tun, das passt zu
  `glucose-adolescent1` mit 20 Seeds.
- **Die Basis ist am stabilsten.** Ihr schlechtester Seed liegt bei 414, über der Grundrate. DQN und
  D + T + εz haben je einen Seed darunter (392 und 387). Das passt zum ersten Glukose-Test, in dem
  das Ensemble am stabilsten war. Mit 10 Seeds ist das aber nicht gesichert.
- **D + T + εz ist hier am schwächsten** (Verdacht, kein Schaden). εz-greedy spielt längere
  Zufallsfolgen ab, bei einer Insulinpumpe ist das riskant.

## Für die Arbeit

Auf einem zweiten, nicht abgestimmten Patienten ist ε → UCB + Prior so gut wie DQN und hat den besten
schlechtesten Seed. Die Rainbow-Bausteine helfen dort nicht. Sie sind für Umgebungen mit schwieriger
Erkundung gedacht, nicht für Glukose.
