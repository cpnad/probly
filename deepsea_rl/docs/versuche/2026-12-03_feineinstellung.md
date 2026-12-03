# Versuch 2026-12-03: Feineinstellung (T32)

**Kurz:** Drei Stellschrauben aus [Kombinationen](2026-12-03_kombinationen.md) wurden nachgestellt.
**Pessimismus im Target hilft auch schwach nicht.** Schon α = 0.1 kostet auf Acrobot (−299 statt −171),
α = 0.2 schadet dort gesichert. **εz-greedy mit μ = 1.5 ist schlechter als mit μ = 2.** Kleineres μ
heißt bei Zipf längere Wiederholungen, und LunarLander leidet gesichert darunter (−50 statt −2.5).
**Bei IDS ist λ fast egal:** Mit 0.03, 0.1 und 0.3 liegt der Gesamtwert bei 0.37 bis 0.42. Deep Sea
lösen alle drei nur in 2 von 5 Seeds, UCB in 4 von 5.

Gehört zu: Todo T32 in [`TODO.md`](../../TODO.md), Ideen I41 bis I43 in [`IDEEN.md`](../../IDEEN.md).

## Aufbau

- Basis `ens_switch_prior`, Seeds wie in T28: Glukose und LunarLander 10, sonst 5. Die Läufe mit
  α = 0.5, μ = 2 und λ = 0.1 stammen aus [Kombinationen](2026-12-03_kombinationen.md).
- Nachrechnen im Ordner `deepsea_rl` (85 Minuten auf 10 Kernen, 200 Läufe), Teil C von `run_nacht.sh`:
  ```sh
  python suite.py --name summary_fein --basis ens_switch_prior --setups ens_switch_prior \
    "ens_switch_prior:target_pessimism=0.1" "ens_switch_prior:target_pessimism=0.2" \
    "ens_switch_prior:eps_repeat_mu=1.5" \
    "ens_switch_prior:directed=ids,ids_lambda=0.03" "ens_switch_prior:directed=ids,ids_lambda=0.3"
  ```
  Bericht: `results/suite/short/summary_fein.txt` (und `.json`).

## Ergebnisse

| Einstellung | IQM Ende | Deep Sea 15 gelöst | MountainCar (oben) | Acrobot (gescheitert) | CartPole | LunarLander | Glukose | schadet |
|---|---|---|---|---|---|---|---|---|
| **Basis** | 0.39 | 4/5 | −188.7 (1) | −171.3 (1) | 160.3 | −2.5 | 439.5 | |
| Pessimismus α = 0.1 | 0.37 | 4/5 | −185.5 (1) | −299.1 (1) | 169.9 | −25.4 | 430.1 | nirgends (Verdacht: Acrobot, Glukose) |
| Pessimismus α = 0.2 | 0.29 | 3/5 | −200.0 (0) | −353.7 (3) | 177.7 | −16.4 | 441.1 | **Acrobot** (p = 0.033) |
| Pessimismus α = 0.5 | 0.24 | 5/5 | −200.0 (0) | −500.0 (5) | **272.9** | −124.8 | 433.3 | **Acrobot, LunarLander** |
| εz-greedy μ = 1.5 | 0.45 | 4/5 | −189.4 (1) | −117.8 (0) | 154.3 | −50.0 | 456.1 | **LunarLander** (p = 0.001) |
| εz-greedy μ = 2 | 0.48 | 4/5 | −173.7 (3) | −94.1 (0) | 178.1 | −31.7 | 455.1 | nirgends |
| IDS λ = 0.03 | 0.38 | 2/5 | −194.8 (1) | **−91.1** (0) | 152.9 | −13.7 | 439.6 | nirgends |
| IDS λ = 0.1 | 0.42 | 2/5 | −185.0 (1) | −115.7 (0) | 157.3 | −6.2 | 446.9 | nirgends (Verdacht: Deep Sea) |
| IDS λ = 0.3 | 0.37 | 2/5 | −186.1 (1) | −241.3 (1) | 153.5 | −6.9 | 447.7 | nirgends |

Gesichert besser als die Basis: nur εz-greedy μ = 1.5 auf Glukose (p = 0.013). Das ist mit Vorsicht zu
lesen, siehe [Bestätigung](2026-12-03_bestaetigung.md).

## Was man daraus ablesen kann

- **Pessimismus im Target passt nicht zu UCB.** Je stärker α, desto schlechter Acrobot. Dort muss
  der Agent lange schwingen, bevor eine Belohnung kommt, und der Abzug α·σ macht genau die wenig
  besuchten Zustände unattraktiv, die er dafür braucht. Der einzige Gewinn ist CartPole mit α = 0.5.
  Dort hilft es, Überschätzung zu dämpfen, aber nur, wenn der Abzug so stark ist, dass er anderswo
  alles kaputt macht. Als negatives Ergebnis abgeschlossen. Optimistisch handeln und pessimistisch
  lernen gehört zu Algorithmen mit getrennter Policy wie SAC und OAC, nicht zu UCB auf Q-Werten.
- **Bei εz-greedy ist μ = 2 richtig, wie im Paper.** Mit μ = 1.5 ist die Zipf-Verteilung schwerer, es
  gibt also mehr sehr lange Wiederholungen. Auf LunarLander wird die Kontrolle dadurch so oft für lange
  Strecken abgegeben, dass das Landen leidet. Wer weniger Kosten bei dichter Belohnung will, müsste
  μ größer wählen (z. B. 3).
- **IDS ist robust gegen λ, aber auf Deep Sea schwächer als UCB.** Kleines λ hilft Acrobot, großes λ
  schadet dort. In allen drei Fällen findet IDS auf Deep Sea seltener zum Ziel als UCB. IDS sucht die
  Aktion mit dem besten Verhältnis von Bedauern zu Informationsgewinn. Bei Deep Sea kostet der
  richtige Weg aber in jedem Schritt etwas, und das Bedauern überwiegt.

## Nächste Schritte

| Frage | Versuch |
|---|---|
| Weniger Kosten bei dichter Belohnung? | εz-greedy mit μ = 3 |
| Pessimismus? | abgeschlossen (negativ) |
| IDS? | bleibt eine Alternative zu UCB ohne Vorteil; λ = 0.1 als Standard lassen |

## Für die Arbeit

Die Feineinstellung bestätigt die Standardwerte aus der Literatur: εz-greedy mit μ = 2 und IDS mit
λ = 0.1. Pessimismus im Lernziel, aus SAC-artigen Verfahren bekannt, verträgt sich nicht mit
UCB-Erkundung. Er macht genau die Zustände unattraktiv, die UCB besuchen will.
