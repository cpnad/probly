# Plan: Hilft probly dem Agenten unter neuen Bedingungen?

Stand 2026-12-14. Nichts davon ist schon gebaut oder gerechnet.

## Forschungsfrage

1. Lernt der Agent so, dass er **ohne Fallback** gut ist? Der Fallback soll nur am Anfang helfen.
2. Spielt der Agent unter **neuen Bedingungen** besser, wenn er mit probly trainiert wurde (Neugier-Bonus, Fallback)?
3. Merkt probly die neuen Bedingungen? Steigt also die epistemische Unsicherheit, und hilft das, wenn es keinen guten Fallback gibt?

## Schritt 1: Trainingsvarianten (SAC, 2 Seeds, gleiche Länge wie bisher)

| Variante | Neugier-Bonus | Fallback im Training |
|---|---|---|
| A ohne probly | aus | aus |
| B nur Bonus | an | aus |
| C Stützräder | an | nur bis Schritt N (z. B. 100k), danach aus |
| D wie bisher | an | immer an (Lauf existiert schon) |

- **Codeänderung für C:** neuer Parameter `fallback_until_step` in `glucose_rl/wrappers.py` (Zeile 82 mit `global_step` verknüpfen) und in der yaml.
- **Optional C′:** Im Fallback-Schritt die tatsächlich gegebene BB-Dosis, zurückgerechnet in den Bereich −1…1, im Replay-Puffer speichern statt der geplanten Aktion. So wird der Agent nicht für die Dosis des Reglers belohnt oder bestraft.
- **Auswertung:** Jedes Modell wird mit und ohne Fallback getestet. Entscheidend ist, wie gut es **ohne** Fallback ist.

## Schritt 2: Neue Bedingungen in simglucose (kein Adapter nötig)

Alle Modelle aus Schritt 1 werden getestet, jeweils mit und ohne Fallback.

| Test | Änderung |
|---|---|
| S0 | ungesehene Testpatienten (schon vorhanden) |
| S1 | größere, spätere oder zusätzliche Mahlzeiten |
| S2 | Mahlzeit nicht angekündigt (Eingabe = 0) |
| S3 | anderer Sensor, mehr Rauschen |
| S4 | Insulinempfindlichkeit ±30 % (wirkt wie Sport oder Krankheit) |

Gemessen werden:
- TIR, Unterzucker und Zeit über 180
- wie oft der Fallback greift
- die mittlere epistemische Unsicherheit im Vergleich zum Training

## Schritt 3: Fallback ohne Wissen über den Patienten (Bezug zu Sepsis)

Der BB-Regler ist ein Sonderfall: In den meisten Simulationen gibt es keinen so guten Fallback. Deshalb ersetzen wir ihn durch eine **allgemeine vorsichtige Aktion**: nur die Basalrate, kein Bolus. Optional zusätzlich ein absichtlich schlechter Fallback, also Zufall, ähnlich wie die Ärzte-Regel bei Sepsis.

Frage: Hilft die Unsicherheit dann noch, oder schadet sie?

## Schritt 4: Anderer Simulator, das T1D Exercise Model der ETH

- **Quelle:** gitlab.com/csb.ethz/t1d-exercise-model
- **Paper:** Deichmann et al., PLOS Comp Biol 2023
- **Lizenz:** Code BSD-3, Patientendaten CC BY-NC

Was der Simulator mitbringt:
- **Sprache:** Python, nur numpy, scipy und pandas.
- **Modell:** Insulin über 2 Unterhaut-Kompartimente ins Plasma. Glukose als Modell nach Bergman-Art mit 2 Kompartimenten. Sport kommt als Aktivitätszählwert hinzu (Ruhe / 30 / 60 / 90 % VO2max).
- **Rechenweg:** Das Modell wird minutenweise mit `odeint` gerechnet. Die rechte Seite `PA_glc_model(y, t, ...)` ist eine eigene Funktion, deshalb lassen sich 3-Minuten-Stücke mit übernommenem Zustand rechnen.
- **Bausteine für einen Ersatz-Regler:** `bolus_calc` (KH/ICR + Korrektur) und `compute_ub` (Basalrate).

Was im Adapter fehlt und wie wir es lösen:

| Fehlt | Lösung |
|---|---|
| Gym-Umgebung, Schritt-API | eigene Klasse um `PA_glc_model`, 3-min-Schritte |
| CGM-Sensor | Sensormodell aus simglucose davorschalten |
| Einheiten | Basal U/h → µU/min (×1e6/60), Bolus U → Rate über 3 min |
| Mahlzeiten | `compute_Ra` vorab je Minute berechnen |
| 33 Eingaben | CGM-/Insulinverlauf, IOB/COB wie in `env.py`, CR = ICR, CF, TDI ≈ Basal·24 + Mahlzeiten/ICR, Alter fest |
| Patientenvielfalt | nur Parametersätze (Standardperson plus Varianten), keine Kohorte mit 30 Patienten |
| Fallback | BB-ähnlich aus `bolus_calc` und `compute_ub` |

- **Aufwand:** etwa 2–3 Arbeitstage, einschließlich Prüfung gegen die eigene Simulation der ETH.
- **Risiken:**
  - `compute_Ra` ist noch nicht gelesen.
  - Die Software ist für ältere Paketversionen gebaut (Python 3.7) und nutzt relative Pfade.
  - Unklar ist, wie empfindlich das Gleichungssystem bei großen Boli rechnet.

Tests im neuen Simulator:
- E0 ohne Sport
- E1 Sport mit 30 / 60 / 90 % über 30–180 min

Wie in Schritt 2 werden alle Varianten aus Schritt 1 verglichen, mit und ohne Fallback.

## Reihenfolge und Ergebnis

1. Schritt 1 starten. Das ist die längste Rechenzeit.
2. Während der Läufe die Auswertung für Schritt 2 und 3 sowie den ETH-Adapter bauen.
3. Am Ende eine Tabelle: Variante × Bedingung, mit TIR ohne und mit Fallback, Fallback-Anteil und Unsicherheit.
