# Gezielte Exploration mit probly: Ensemble-DQN und UCB auf Deep Sea

Diese Datei erklärt den Gedanken hinter dem Projekt: warum ein normaler DQN bei
Deep Sea scheitert, wie ein probly-Ensemble Unsicherheit misst und wie UCB diese
Unsicherheit zum Erkunden nutzt. Am Ende stehen die Ergebnisse und ihre Grenzen.

Code: `deepsea_agents.py` (Agenten), `compare.py` (Experimente und Plots).

---

## 1. Das Problem: Deep Sea

Deep Sea (aus bsuite) ist ein N×N-Gitter. Der Agent startet oben links und sinkt
mit jedem Schritt eine Zeile tiefer. Er wählt dabei nur „links“ oder „rechts“.

```
Start ●
      ↘
        ↘           Jeder Schritt nach rechts kostet 0.01/N.
          ↘         Nur wer N-mal hintereinander rechts wählt,
            ↘       bekommt am Ende unten rechts +1.
              ★
```

- Optimaler Return: **0.99** (1 minus die Kosten für N Schritte nach rechts).
- Immer links: Return **0**, ohne Kosten. Das ist die „bequeme“ Falle.
- Welche Aktion „rechts“ bedeutet, ist pro Feld zufällig festgelegt
  (`mapping_seed=42`). Der Agent kann es also nicht einfach auswendig lernen.

**Warum ε-greedy scheitert:** Ein zufällig handelnder Agent trifft den richtigen
Weg mit Wahrscheinlichkeit (1/2)^N.

| N | Chance pro Episode | erwartete Episoden bis zum ersten Treffer |
|---|---|---|
| 5 | 1/32 | ca. 32 |
| 10 | 1/1.024 | ca. 1.000 |
| 15 | 1/32.768 | ca. 33.000 |
| 20 | ca. 1/1.000.000 | ca. 1.000.000 |

Ohne Belohnung lernt der DQN nur „rechts kostet etwas, links nicht“ und geht noch
öfter nach links. Zufälliges Erkunden reicht hier nicht. Der Agent muss **gezielt**
dorthin gehen, wo er noch nichts weiß. Das nennt man *Deep Exploration*.

---

## 2. Die Idee: Unsicherheit messen und ihr folgen

Ein DQN schätzt Q(s, a), den erwarteten Return für Aktion a im Zustand s. Er sagt
aber nicht, **wie sicher** er sich ist. Ein Zustand, den der Agent tausendmal
gesehen hat, und einer, den er nie gesehen hat, sehen für ihn gleich aus.

Unser Ansatz in drei Schritten:

1. **Ensemble:** K = 5 Q-Netze statt einem.
2. **Unsicherheit σ:** Wo sich die 5 Netze uneinig sind, weiß der Agent wenig.
3. **UCB:** Aktionen mit großer Unsicherheit bekommen einen Bonus und werden
   deshalb ausprobiert.

### Was ist epistemische Unsicherheit?

| Art | Bedeutung | Verschwindet mit mehr Daten? |
|---|---|---|
| **epistemisch** | Unwissen des Modells („hab ich noch nicht gesehen“) | ja |
| **aleatorisch** | echter Zufall in der Umgebung | nein |

Für die Exploration zählt nur die **epistemische** Unsicherheit. Nur sie sagt, wo es
sich lohnt hinzuschauen. Deep Sea ist hier deterministisch, es gibt also keine
aleatorische Unsicherheit.

---

## 3. Woher das Ensemble seine Unsicherheit bekommt

Ein Ensemble misst nur dann sinnvoll Unsicherheit, wenn seine Mitglieder
**verschieden** sind. Dafür sorgen drei Dinge:

### a) Verschiedene Startgewichte (probly)

```python
self.members = ensemble(base, num_members=5, reset_params=True)
```

probly kopiert das Basisnetz 5-mal und initialisiert jede Kopie neu. Vor dem
Training sagen die 5 Netze also verschiedene Q-Werte voraus.

### b) Bootstrap-Masken

Jede Transition (s, a, r, s') bekommt beim Speichern eine Maske, z. B.
`[1, 0, 1, 1, 0]`. Mitglied k lernt nur aus Transitionen, bei denen seine Maske 1
ist (Wahrscheinlichkeit p = 0.5).

```python
mask = (torch.rand(k) < cfg.mask_prob).float()
loss = (mask * (q - target) ** 2).sum() / mask.sum()
```

So sieht jedes Mitglied einen etwas anderen Datensatz. Wo es viele Daten gibt,
lernen trotzdem alle dasselbe, und σ wird klein. Wo es kaum Daten gibt, bleiben sie
verschieden, und σ bleibt groß. Genau das ist die gewünschte Eigenschaft.

### c) Eigenes Target pro Mitglied

Beim DQN-Update ist das Ziel `r + γ · max Q_target(s', ·)`. Würden alle Mitglieder
denselben Mittelwert als Ziel nutzen, würden sie sich mit der Zeit angleichen und
σ würde verschwinden. Deshalb nutzt Mitglied k nur sein **eigenes** Target-Netz:

```python
target = r + gamma * (1 - done) * target_net(s2).max(dim=2).values  # (K, B), je Mitglied
```

Damit bleibt jedes Mitglied eine eigenständige Hypothese darüber, wie die Welt
aussieht.

---

## 4. Was macht probly genau?

| Schritt | wer macht es | Code |
|---|---|---|
| 5 verschieden initialisierte Q-Netze bauen | **probly** `ensemble(...)` | `QEnsemble.__init__` |
| Vorhersagen aller Mitglieder als Stichprobe sammeln, Form (B, A, K) | **probly** `representer(...).predict(x)` | `QEnsemble.__call__`, `mean_and_sigma` |
| Varianz in epistemisch und aleatorisch zerlegen | **probly** `SecondOrderVarianceDecomposition` | `QEnsemble.mean_and_sigma` |
| Bootstrap-Masken, eigene Targets, Replay-Buffer, Training | eigener Code (torch) | `train()` |
| UCB-Regel Q̄ + β·σ | eigener Code | `act()` in `train()` |

Die Varianzzerlegung von probly:

```
Gesamtvarianz = aleatorisch + epistemisch
```

Unsere Netze geben pro Aktion nur einen Punktwert aus, keine Verteilung. Deshalb
ist der aleatorische Teil 0 und der epistemische Teil genau die Varianz der
Q-Werte über die 5 Mitglieder:

```python
out = self._representer.predict(x)                         # probly-Sample (B, A, K)
q_mean = out.tensor.mean(dim=out.sample_axis)              # Q̄
sigma = SecondOrderVarianceDecomposition(out).epistemic.sqrt()  # σ
```

Geprüft: Das σ von probly stimmt mit der direkt berechneten Standardabweichung
überein (Abweichung unter 10⁻⁸). Die Läufe liefern mit beiden Varianten exakt
dieselben Ergebnisse.

---

## 5. UCB: Upper Confidence Bound

Die Aktionsregel:

```
a = argmax_a [ Q̄(s, a) + β · σ(s, a) ]
```

- **Q̄(s, a):** Mittelwert der 5 Mitglieder, die beste Schätzung.
- **σ(s, a):** epistemische Unsicherheit, wie uneinig die Mitglieder sind.
- **β:** Gewicht der Neugier (hier 2). β = 0 ist rein gierig.

Das Prinzip heißt **„Optimismus bei Unsicherheit“**: Man nimmt für jede Aktion den
besten plausiblen Wert an, also eine obere Schranke. Eine unbekannte Aktion
könnte gut sein, also probiert man sie. Sobald man sie kennt, sinkt σ und der
Bonus verschwindet von selbst. Anders als ε-greedy braucht UCB dafür keinen Zufall.

| | ε-greedy | UCB |
|---|---|---|
| Wie wird erkundet? | zufällig, mit Wahrscheinlichkeit ε | gezielt, wo σ groß ist |
| Erkundet auch Bekanntes? | ja, verschwendet Schritte | nein, der Bonus ist dort klein |
| Über mehrere Schritte gezielt? | nein, jeder Schritt ist unabhängig zufällig | ja, folgt σ Feld für Feld in die Tiefe |

---

## 6. Warum zuerst ε-greedy und dann UCB?

Reines UCB von Anfang an war in den Versuchen **schlecht**. Der Grund: Zu Beginn
kommt σ nur aus den zufälligen Startgewichten. Es zeigt dann nicht, „wo ich wenig
weiß“, sondern ist überall zufällig verteilt. UCB folgt dann einem Rauschen.

Darum gibt es die Variante **ε → UCB**:

1. **Episode 0 bis 299: ε-greedy.** Der Agent sammelt breit Daten. Die Mitglieder
   lernen die oft besuchten Zustände (vor allem „links“), und dort wird σ klein.
2. **Ab Episode 300: UCB.** σ ist jetzt nur noch dort groß, wo der Agent selten
   war, also auf dem Weg nach rechts unten. UCB folgt genau dieser Spur.

In der σ-Heatmap (`results/poc/heatmaps_size*.png`) sieht man das: Bei ε → UCB
liegt das hohe σ auf der Diagonale, also auf dem Weg zum Ziel.

---

## 7. Ergebnisse

Gleiches Budget für alle: gleiche Episoden, gleiche Seeds, ein Trainingsschritt
pro Umgebungsschritt. „gelöst“ heißt: Return 0.99 ohne Zufall am Ende des Trainings.

### Deep Sea 10×10, 1.000 Episoden, 10 Seeds

| Variante | gelöst | Ziel gefunden | erster Treffer (Median) |
|---|---|---|---|
| DQN, ε-greedy | 3/10 | 3/10 | Ep. 306 |
| Ensemble, ε-greedy | 5/10 | 5/10 | Ep. 262 |
| Ensemble, UCB | 5/10 | 6/10 | Ep. 664 |
| **Ensemble, ε → UCB** | **10/10** | **10/10** | Ep. 291 |

- ε → UCB gegen DQN: Fisher-Test p ≈ 0.003. Gegen Ensemble ε-greedy: p ≈ 0.03.
- Bis Episode 300 laufen „Ensemble, ε-greedy“ und „ε → UCB“ mit gleichem Seed
  identisch. ε-greedy findet das Ziel nur in 5 Seeds. Die übrigen 5 Seeds hat also
  die **UCB-Phase selbst** gefunden.

### Deep Sea 15×15, 2.000 Episoden, 10 Seeds

| Variante | gelöst | Ziel gefunden |
|---|---|---|
| DQN, ε-greedy | 0/10 | 0/10 |
| Ensemble, ε-greedy | 0/10 | 0/10 |
| Ensemble, UCB | 0/10 | 0/10 |
| **Ensemble, ε → UCB** | **1/10** | **1/10** |

Bei 15×15 stößt der Ansatz an seine Grenze. Nur ε → UCB löst überhaupt einen Seed.

---

## 8. Fazit und Grenzen

**Proof of Concept:** Bei 10×10 zeigt sich der erwartete Effekt. Die epistemische
Unsicherheit aus dem probly-Ensemble lenkt die Exploration gezielt zum Ziel, und
ε → UCB löst alle Seeds, die Baselines nur 3 bis 5 von 10.

**Grenzen:**

- **Skaliert noch nicht:** Bei 15×15 ist σ nach dem Training sehr klein (höchstens
  ca. 0.01, siehe Heatmap). Vermutung, nicht getestet: Die Mitglieder übertragen ihr
  Wissen aus bekannten Zuständen auf unbekannte, sodass σ dort zu schnell schrumpft
  und der Bonus β·σ nicht mehr bis ans Ziel trägt.
- **σ ganz am Anfang ist nicht aussagekräftig:** Es kommt nur aus den Startgewichten.
  Reines UCB war darum schlechter als ε → UCB (siehe Tabelle bei 10×10).
- **Nur eine Einstellung getestet:** β = 2, K = 5, Umschalten bei Episode 300,
  eine feste Karte (`mapping_seed=42`) und 10 Seeds.

**Mögliche nächste Schritte:**

1. **Randomized Prior Functions** (Osband et al., 2018): Zu jedem Mitglied kommt
   ein festes, zufälliges Prior-Netz, das nicht trainiert wird. So bleibt σ in
   unbekannten Zuständen groß. Das ist der bekannte Weg, Deep Sea bei großem N zu lösen.
2. **β und Umschaltzeitpunkt variieren**, z. B. β ∈ {1, 2, 5, 10}.
3. **Thompson Sampling** (Bootstrapped DQN): Pro Episode ein zufälliges Mitglied
   wählen und ihm folgen. Das ist die Standard-Alternative zu UCB.
4. Mehrere Karten (`mapping_seed`) und mehr Seeds für belastbare Aussagen.

---

## 9. Selbst ausführen

```sh
source .venv/bin/activate
python compare.py                     # 10×10, 1.000 Episoden, Seeds 0 1 2 (ca. 2 Min.)
python compare.py --seeds 0 1 2 3 4 5 6 7 8 9 --out results/poc          # ca. 6 Min.
python compare.py --size 15 --episodes 2000 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/poc  # ca. 23 Min.
python compare.py --beta 5 --switch-episode 200                         # andere Einstellungen
```

Die Plots landen in `results/` bzw. `results/poc/`.
