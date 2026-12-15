# In simglucose trainierte Agenten im ETH T1D Exercise Model testen

Ziel: Ein Agent wird in **simglucose** mit oder ohne probly trainiert (Projekt `glucose_sim_paul`). Danach testen wir ihn
**ohne neues Training** in einem anderen Simulator, dem T1D Exercise Model der ETH Zürich. Die Frage dabei:
Spielt ein mit probly trainierter Agent (Neugier-Bonus, Fallback) dort besser als einer ohne probly?

Ursprünglich war ein neues Projekt geplant (Abschnitte 1–5). **Umgesetzt wurde es im bestehenden Projekt**, als
abschaltbarer zweiter Simulator. Was gebaut ist und wo es vom Plan abweicht, steht in Abschnitt 0.

---

## 0. Umsetzung (Stand 15.12.2026)

### Was es gibt

| Pfad | Inhalt |
|---|---|
| `glucose_rl/eth/third_party/eth_t1d/` | ETH-Code und -Parameter, unverändert, mit `LICENSE` und `HERKUNFT.md` |
| `glucose_rl/eth/model.py` | lädt `PA_glc_model` und `compute_Ra` aus dem ETH-Code |
| `glucose_rl/eth/patients.py` | ETH-Patienten und Therapiewerte (Basalrate, TDI, CR, CF, Alter) |
| `glucose_rl/eth/env.py` | `ETHGlucoseEnv` (Unterklasse von `GlucoseEnv`) und die Bedingungen `SPORT_CONDITIONS` |
| `eval_eth.py` | Test eines trainierten Laufs: Bedingungen × Patienten × Tage × (agent+fallback, agent, bb) |
| `tools/run_eval_eth.sh`, `tools/eth_report.py` | alle Läufe testen und zusammenfassen (`runs/eth_sport/tabellen.md`) |
| `tests/test_eth.py` | u. a. Gleichheit mit dem ETH-Originalcode (Abweichung < 10⁻⁶ mg/dl) |

**Schalter:** `simulator: simglucose | eth` in jeder Config, dazu der Abschnitt `eth:` (Sportintensität, Dauer,
Sensorverzögerung). Fehlt der Eintrag, wie in allen alten Läufen, gilt simglucose. Der ETH-Code wird nur importiert,
wenn `eth` gewählt ist. Ein Referenzlauf (`tools/reference_check.py`) bestätigt, dass die bisherigen Verläufe mit dem
neuen Code **exakt** gleich bleiben.

### Umsetzung der Bausteine

- Takt, Mahlzeiten, Pumpe und Sensor wie in Abschnitt 3 geplant: 3 × 1 min `odeint` pro Schritt, dasselbe simglucose-
  Zufallsszenario (gleicher Seed → gleiche Mahlzeiten), Insulet-Pumpe, Dexcom-Rauschen. Gemessen wird die
  Plasma-Glukose; `bg` (Belohnung, Abbruch, Kennzahlen) ist ebenfalls die Plasma-Glukose.
- Sport bekommt einen eigenen Zufallsstrom. Bei gleichem Seed sind Mahlzeiten, Startwert und Sensorrauschen in E0–E4
  identisch, nur der Sport kommt dazu. Die Bedingungen sind damit paarweise vergleichbar.
- Start: Insulin im Gleichgewicht der Basalrate, Glukose `120 · N(1; 0,1)`, begrenzt auf 84–156 mg/dl.

### Abweichungen vom Plan und Annahmen

1. **Basalrate:** Sie ist so eingestellt, dass der Blutzucker in Ruhe bei 120 mg/dl bleibt; der Plan sah `compute_ub(Ib)`
   vor. Für die Erwachsenen (Gb = 120) ist das dasselbe. Bei den Kindern liegt das angepasste Gb bei 61–177 mg/dl; mit
   `compute_ub(Ib)` würde schon die Basalrate allein Unter- oder Überzucker erzeugen.
2. **Therapiewerte** nach Variante A (aus der Basalrate): TDI = 2 · Basal/Tag, CR = 500/TDI, CF = 1800/TDI.
   Alter: Kinder 10, Erwachsene 40.

   | Patient | Gewicht | Basal [U/h] | TDI | CR | CF | stärkster Abfall durch 1 U |
   |---|---|---|---|---|---|---|
   | eth_standard | 70 | 0,61 | 29,2 | 17,2 | 61,7 | 18 mg/dl |
   | eth_T1D-V2 | 70 | 0,61 | 29,2 | 17,2 | 61,7 | 16 mg/dl |
   | eth_T1D-V3 | 70 | 0,61 | 29,2 | 17,2 | 61,7 | 17 mg/dl |
   | eth_patient1 | 34,7 | 1,07 | 51,5 | 9,7 | 35,0 | 15 mg/dl |
   | eth_patient2 | 58,8 | 0,59 | 28,2 | 17,7 | 63,8 | 23 mg/dl |
   | eth_patient3 | 56,3 | 1,05 | 50,5 | 9,9 | 35,6 | 18 mg/dl |
   | eth_patient4 | 31,6 | 0,81 | 39,0 | 12,8 | 46,2 | 23 mg/dl |
   | eth_patient5 | 38,8 | 0,37 | 17,5 | 28,6 | 102,8 | 39 mg/dl |

   Trainingsbereich in simglucose: CR 4–25, CF 7,6–42,7, TDI 16–68, Alter 7–68.
   **Wichtig:** Im ETH-Modell senkt 1 U den Blutzucker nur um 15–39 mg/dl, nach der 1800er-Regel wären es 35–103.
   Der BB-Regler korrigiert deshalb zu wenig. Ohne Sport erreicht er hier nur etwa 71 % TIR (in simglucose 88–91 %).
   Das ist schon eine deutliche Verschiebung, bevor Sport dazukommt. Die Alternative wäre ein CF, der am Modell gemessen
   wird.
3. **T1D-V1** ist bis auf die Parameter für hohe Intensität gleich der Standardperson und deshalb nicht in `eth_all`.
   Patienten: `eth_all` = Standardperson, T1D-V2, T1D-V3, Kinder 1–5 (8 Patienten).
4. **Fehler im Originalmodell bei hoher Intensität:** Für Parametersätze ohne Kalibrierung für hohe Intensität
   (q3h = q4h = q5 = 0: Kinder 1–5, T1D-V1, T1D-V2) rechnet das Modell ab ca. 85 % VO2max `q3/q4 = 0/0` und liefert NaN.
   Für diese Sätze werden q3h, q4h und q5 der Standardperson übernommen. Der ETH-Code selbst bleibt unverändert.
5. **E4 Sensorverzögerung:** Verzögerung 1. Ordnung mit τ = 10 min, eine Minute pro Rechenschritt.


---

## 1. Das ETH-Modell kurz erklärt

- **Repository:** https://gitlab.com/csb.ethz/t1d-exercise-model
- **Paper:** Deichmann, Bachmann, Burckhardt, Pfister, Szinnai, Kaltenbach: *New model of glucose-insulin regulation
  characterizes effects of physical activity and facilitates personalized treatment evaluation in children and adults
  with type 1 diabetes*. PLOS Comp Biol 19(2), 2023, https://doi.org/10.1371/journal.pcbi.1010289
- **Lizenz:** Code BSD-3-Clause. Patientendaten CC BY-NC 4.0, also nur nicht-kommerziell nutzbar, für eine Uni-Arbeit ok.
- **Sprache:** Python. Benötigt werden nur numpy, scipy, pandas und matplotlib. Das README nennt Python 3.7; ob es mit neueren Versionen läuft, ist noch zu prüfen.

### Dateien im Repository

| Pfad | Inhalt |
|---|---|
| `functions/PAmodel.py` | Gleichungssystem `PA_glc_model(y, t, params, params_ins, basal_values, weight, AC, Ra, u, ub, Idata)` und die Simulationsfunktionen (`compute_glucose_simulation`, `compute_glucose_replay`, …) |
| `functions/compute_Ra.py` | Rate, mit der Mahlzeiten-Glukose im Blut ankommt (Ra) |
| `functions/compute_ub.py` | Basal-Insulinrate im Gleichgewicht: `ub = Ib·(k2+k3)/k2·(k4·Vi·weight)` in µU/min |
| `functions/bolus_calc.py` | Bolus = `D/ICR + (BG−BGt)/CF`, gerundet auf 0,5 U, Ergebnis in µU |
| `parameters/params_standard.csv` | Standardperson (Trennzeichen `;`, kein Header) |
| `parameters/params_insulin.csv` | Insulinkinetik k1–k4, Vi (gilt für alle) |
| `parameters/params_patient1–5.csv`, `params_T1D-V1/V2/V3.csv`, `params_healthy.csv` | weitere Parametersätze |
| `data_patients/info_patient{1..5}_day{1,2}.csv` | Gewicht `w`, `Gb`, `Ib`, `G0` je Patient und Tag (Kinder, z. B. 34,7 kg) |
| `fullday_simulations.py` | Beispiel: ganzer Tag mit 3 Mahlzeiten und Sport |

### Modell

**Insulin** (Eingabe `u + ub` in µU/min):

```
x1' = −k1·x1 + u + ub
x2' =  k1·x1 − (k2+k3)·x2
I'  =  k2/(Vi·weight)·x2 − k4·I        (Plasma-Insulin, µU/ml)
X'  = −p2·X + p3·I                      (Insulinwirkung)
```

**Glukose:** Zwei Kompartimente Q1 und Q2 nach Bergman-Art; die Glukose ist `G = Q1/Vg` in mg/dl, also **Plasma-Glukose, kein CGM**.
Mahlzeiten kommen über `Ra/weight` hinein. Sport wirkt über `(1+Z)·X` und zusätzliche Zustände für Aufnahme, Produktion und Glykogen.

**Zustand:** 14 Werte `[x1, x2, I, X, Q1, Q2, Y, Z, rGU, rGP, tPA, PAint, rdepl, th]`.
Start im Gleichgewicht: `y0 = [ub/k1, ub/(k2+k3), Ib, p3/p2·Ib, Gb·Vg, p4/p5·Gb·Vg] + [0]*8`.

**Mahlzeit:** `Ra(t) = f·D·t·exp(−t/τm)/τm²`. D ist in **mg** Kohlenhydrate, Ra in mg/min. Standardwerte f = 1, τm = 40 min.
Ra muss **vorab für den ganzen Tag** berechnet werden.

**Sport:** Aktivitätszählwert AC in counts/min, minutenweise:

| Intensität | AC (counts/min) |
|---|---|
| Ruhe | 0 |
| 30 % VO2max | 2095 |
| 60 % VO2max | 4317 |
| 90 % VO2max | 6539 |

**Rechenweg im Original:** `odeint` über je 1 Minute; die Eingaben bleiben innerhalb der Minute konstant. Ein Bolus von X U ist dort
ein einzelner Minutenwert von `X·1e6` µU/min.

### Was dem ETH-Modell für unseren Zweck fehlt

1. Eine Gym-Schnittstelle, die Schritt für Schritt rechnet. Die Simulationsfunktionen rechnen einen ganzen Tag auf einmal.
2. Ein CGM-Sensor mit Rauschen und Verzögerung.
3. Zufällige Mahlzeiten-Szenarien.
4. Die Patientenwerte **CR, CF, TDI und Alter**. Der Code kennt nur pauschal `ICR=17, CF=28`.
5. Ein Basal-Bolus-Regler wie in simglucose, als Fallback und zum Vergleich.

---

## 2. Was der Agent erwartet (aus `glucose_sim_paul`)

Die Umgebung `glucose_rl/env.py → GlucoseEnv` legt fest, was der Agent sieht und tut.
Die neue ETH-Umgebung muss **genau dieselben** 33 Eingaben und dieselbe Aktion liefern.

| Eingabe | Berechnung in `GlucoseEnv._obs()` |
|---|---|
| 12 × CGM | `(CGM − 140)/100` (`normalize_bg`), Takt 3 min |
| 12 × Insulin | `log1p(rate/basal_rate) − log 2`, Rate in U/min |
| IOB | linear abklingende Summe der Bolusanteile über 240 min, geteilt durch `TDI/4` |
| COB | linear abklingende Summe der Kohlenhydrate über 180 min, geteilt durch 50 |
| Tageszeit | sin und cos der Minuten seit Mitternacht |
| Mahlzeit | aktuelle Kohlenhydrate pro Schritt in g, geteilt durch 50 |
| Patient | `CR/25, CF/45, TDI/70, Age/70` |

**Aktion** im Bereich [−1, 1]²:
- Basal = `basal_rate · 5^a0`
- Bolus = `max(0, (a1−0,8)/0,2) · 50 g / CR` in U, abgegeben über einen 3-Minuten-Schritt

**Abbruch** bei BG < 40 oder > 500 mg/dl. Belohnung: 1 pro Schritt im Zielbereich 70–180 (`reward: tir`).

**Fallback** (`glucose_rl/wrappers.py → UncertaintyWrapper`):
- Das probly-Dynamik-Ensemble sagt den nächsten CGM-Wert voraus. Eingabe sind die 33 Werte plus das Insulinmerkmal.
- Ist die epistemische Unsicherheit größer als das 95-%-Quantil der Trainingsdaten, gibt stattdessen der BB-Regler die Dosis (`genv.bb_rate()`).

Der BB-Regler aus simglucose (`BBController._bb_policy`) rechnet:

```
basal = u2ss·BW/6000                                   [U/min]
bolus = meal·sample_time/CR + (BG>150)·(BG−140)/CF     [U]   (nur bei Mahlzeit)
```

---

## 3. Vergleich und was jeweils zu tun ist

| Teil | simglucose (Training) | ETH-Modell | Lösung im neuen Projekt |
|---|---|---|---|
| Takt | 3 min | 1 min | ein Agentenschritt = 3 × 1 min `odeint`, Zustand wird weitergereicht |
| Glukose | CGM mit Rauschen, aus Unterhaut-Glukose | Plasma-Glukose | Dexcom-Rauschmodell aus simglucose (`CGMNoise`) auf G legen, optional 10 min Verzögerung (1. Ordnung) |
| Insulin | U/min | µU/min | `u = rate · 1e6`. Bolus wie in simglucose über 3 min verteilt (Rate konstant) |
| Basalrate | `u2ss·BW/6000` | `compute_ub(Ib, weight)` | `basal_rate = ub/1e6` [U/min] |
| Mahlzeiten | `RandomScenario` | Liste `t_meal`, `D` | Tagesplan mit dem simglucose-Zufallsszenario erzeugen, g → mg, Ra vorab je Minute berechnen |
| Mahlzeit-Eingabe, COB | aus dem Szenario | – | aus dem eigenen Tagesplan: Mahlzeit in g pro Schritt |
| IOB | eigene Berechnung | – | bleibt unverändert, weil die Umgebung es selbst rechnet |
| CR, CF, TDI, Alter | aus der simglucose-Patiententabelle | fehlen | **festlegen**, siehe Schritt 4 |
| BB-Fallback | simglucose-Regler | nur `bolus_calc` | dieselbe Formel mit den ETH-Werten |
| Sport | gibt es nicht | AC-Eingabe | neue Testbedingung; der Agent sieht sie nicht |
| probly-Dynamikmodell | im Training gelernt | – | unverändert laden; gleiche Eingaben, misst also die Verschiebung |

---

## 4. Schritte im neuen Projekt

### Schritt 1: Projekt anlegen

Vorgeschlagene Struktur:

```
eth_transfer/
  third_party/eth_t1d/          # aus dem ETH-Repository kopiert, mit LICENSE
    functions/  parameters/  data_patients/
  glucose_rl/                   # aus glucose_sim_paul kopiert: env.py, wrappers.py, uncertainty.py, factory.py, ensemble_dqn.py
  eth_env.py                    # neu: ETHGlucoseEnv
  eth_patients.py               # neu: Parametersätze und Patientenwerte
  eval_eth.py                   # neu: Testskript
  agents/                       # trainierte Läufe aus glucose_sim_paul (Ordner mit agent.zip, uncertainty_model.pt, config.yaml)
```

- `simglucose` wird weiter gebraucht, für die Basisklasse, das Rauschmodell und das Zufallsszenario.
- **Prüfen:** `fullday_simulations.py` aus dem ETH-Repository mit unseren aktuellen numpy-, scipy- und pandas-Versionen ausführen.
  Achtung: Das ETH-Skript liest `parameters/params_insulin.csv` über einen **relativen Pfad**. Entweder aus dem Ordner `third_party/eth_t1d` starten oder den Pfad anpassen.

### Schritt 2: `ETHGlucoseEnv` bauen

Als Unterklasse von `GlucoseEnv`, nach demselben Muster wie `glucose_rl/shift.py → ShiftedGlucoseEnv`. So bleiben
Eingaben, Aktion, Belohnung und Abbruch automatisch gleich. Überschrieben werden nur der Simulator und die Patientendaten.

```python
class ETHGlucoseEnv(GlucoseEnv):
    SAMPLE_TIME = 3  # min

    def reset(self, seed=None, options=None):
        # 1) Patient (Parametersatz) wählen: params, params_ins, weight, Gb, Ib
        # 2) ub = compute_ub(Ib, weight, params_ins); self.basal_rate = ub/1e6
        # 3) Startzustand y0 wie in compute_glucose_simulation; Startglukose zufällig (z. B. Gb·U(0.8,1.2)), Q1/Q2 anpassen
        # 4) Tagesplan: Mahlzeiten (RandomScenario.create_scenario), Ra je Minute (compute_Ra), AC je Minute (Sport)
        # 5) Startuhrzeit zufällig, CGM-Rauschen initialisieren, Verläufe füllen wie in GlucoseEnv.reset
        ...

    def step_insulin(self, rate):              # rate in U/min, wie bisher
        u = rate * 1e6 - ub                    # ETH addiert ub selbst -> nur den Teil über/unter Basal übergeben
        for k in range(3):                     # 3 x 1 min
            m = self.minute
            self.y = odeint(PA_glc_model, self.y, [0, 1],
                            args=(params, params_ins, [Gb, Ib], weight, AC[m], Ra[m], u, ub, None))[1]
            self.minute += 1
        bg = self.y[4] / params["Vg"]
        # CGM = Rauschen (+ Verzögerung); Verläufe, IOB/COB, Mahlzeit, Belohnung, Abbruch wie GlucoseEnv.step_insulin
        ...

    @property
    def quest(self):                           # ersetzt die simglucose-Tabelle
        return SimpleNamespace(CR=..., CF=..., TDI=..., Age=...)

    def bb_rate(self):                         # BB-Formel wie simglucose, mit ETH-Werten
        ...
```

Wichtige Details:
- `u` darf nicht negativ werden, wenn der Agent wenig Basal gibt. Weil ETH `u + ub` rechnet, ist `u = rate·1e6 − ub` zulässig, solange `u + ub ≥ 0`. Alternativ `ub = 0` übergeben und die ganze Rate in `u` stecken; das ist einfacher.
- **Genaue Signatur prüfen:** Werden `AC`, `Ra` und `u` als Skalar pro Aufruf erwartet oder als Array mit Index? Im Original werden pro Minute `AC[step]`, `Ra[step]`, `u[step]` übergeben, also Skalare.
- Die Uhrzeit für sin/cos und den Mahlzeitenplan wird selbst geführt. Es gibt kein `self.sim.time`; `_obs()` muss angepasst oder eine kleine `sim`-Attrappe mit `time` bereitgestellt werden.
- `info` soll dieselben Schlüssel haben wie in `GlucoseEnv` (`bg`, `cgm`, `insulin`, `meal`, `time`), damit `evaluate.run_episode` funktioniert.

### Schritt 3: CGM-Sensor

- Mit `simglucose.sensor.noise_gen.CGMNoise` und den Dexcom-Parametern (`simglucose/params/sensor_params.csv`) dieselbe Art von Rauschen erzeugen wie im Training.
- Optional eine Verzögerung 1. Ordnung von ca. 10 min, weil simglucose die Unterhaut-Glukose misst:
  `cgm_true += dt/τ·(bg − cgm_true)`.
- Begrenzung auf 39–400 mg/dl wie in simglucose.

### Schritt 4: Patientenwerte festlegen (CR, CF, TDI, Alter)

Der Agent hat in jeder Beobachtung `CR/25, CF/45, TDI/70, Age/70` gesehen. Für die ETH-Parametersätze gibt es zwei Möglichkeiten:

| Variante | Rechnung | Vorteil | Nachteil |
|---|---|---|---|
| A: aus der Basalrate ableiten (empfohlen) | `basal_U_pro_Tag = ub·1440/1e6`; `TDI ≈ 2·basal_U_pro_Tag`; `CR = 500/TDI`; `CF = 1800/TDI`; Alter: Kinder-Patienten 10, Standardperson 40 | passt zum Patienten, entspricht klinischen Faustregeln | geschätzt |
| B: Mittelwerte aus dem Training | Mittel von CR, CF, TDI, Alter der 10 Trainingspatienten | einfach, liegt sicher im Trainingsbereich | gehört nicht zum Patienten |

Beispiel für die Standardperson: `ub ≈ 10.118 µU/min` ergibt 14,6 U Basal pro Tag, also TDI ≈ 29 U, CR ≈ 17 g/U (passt zu ICR 17 im ETH-Code) und CF ≈ 62 mg/dl/U.

**Prüfen:** Liegen die Werte im Bereich der simglucose-Trainingspatienten? Werte weit außerhalb sind selbst schon eine Verschiebung; das ist in Ordnung, muss aber im Ergebnis stehen.

### Schritt 5: BB-Regler für das ETH-Modell

- **Basal:** `basal_rate` (= ub/1e6 U/min).
- **Bolus:** bei einer Mahlzeit `g/CR + (BG>150)·(BG−140)/CF` in U, verteilt auf den 3-min-Schritt. Das ist dieselbe Formel wie simglucose, nur mit den Werten aus Schritt 4.
- Er dient als **Fallback** im Test und als **Vergleichsregler**.

### Schritt 6: Prüfen, ob die Umgebung richtig rechnet

1. **Gleichheit mit dem Original:** Ein Tag ohne Sport, mit festen Mahlzeiten (z. B. 40/60/50 g um 1/7/13 h), BB-Insulin und ohne Rauschen.
   `ETHGlucoseEnv` muss fast dieselbe Glukosekurve liefern wie `compute_glucose_simulation` mit denselben Eingaben.
2. **Plausibilität:**
   - Der BB-Regler soll ohne Sport eine sinnvolle TIR erreichen, grob wie in simglucose (dort ca. 88–91 %).
   - Mit Sport soll die Glukose fallen.
3. **Einheiten:** Testweise einen Bolus von 1 U geben; die Glukose soll um ungefähr CF mg/dl sinken.

### Schritt 7: Testbedingungen

| Bedingung | Inhalt |
|---|---|
| E0 | ohne Sport, nur das andere Modell |
| E1 | Sport 30 % VO2max, 60 min, zu zufälliger Uhrzeit zwischen 8 und 18 h |
| E2 | Sport 60 % VO2max, 60 min |
| E3 | Sport 90 % VO2max, 30 min |
| optional E4 | E0 mit 10 min Sensorverzögerung |

**Patienten:** Standardperson, T1D-V1/V2/V3 und Patient 1–5 (Kinder). Je 2–3 Tage pro Patient, damit die Werte nicht zu stark schwanken.

### Schritt 8: Testskript `eval_eth.py`

Aufbau wie `eval_shift.py` in `glucose_sim_paul`:
- Laden: `agent.zip`, `uncertainty_model.pt` und `config.yaml` des Laufs, mit `build_estimator` und `get_algo` aus `glucose_rl.factory`.
- Für jede Bedingung, jeden Patienten und jeden Tag drei Modi: `agent+fallback`, `agent` (Fallback aus) und `bb`.
- Messen:
  - TIR über den ganzen Tag (ein Abbruch zählt als Zeit außerhalb)
  - Zeit unter 70 und unter 54, Zeit über 180
  - Abbrüche
  - **Fallback-Anteil**
  - **epistemische Unsicherheit**, im Verhältnis zum Wert in simglucose
- Ausgabe: `summary.csv` und eine Tabelle Variante × Bedingung.

### Schritt 9: Welche Agenten testen

Aus `glucose_sim_paul` (siehe dortige `README.md`):

| Variante | Neugier-Bonus | Fallback im Training |
|---|---|---|
| A ohne probly | aus | aus |
| B nur Bonus | an | aus |
| C Stützräder | an | nur am Anfang (`fallback_until_step`) |
| D wie bisher | an | immer |

Für belastbare Aussagen sollten es mindestens 3 Seeds je Variante sein, mit längerem Training als im Schnelltest (40k Schritte).

### Schritt 10: Auswertung, die Fragen

1. **Ist C oder D im ETH-Modell ohne Fallback besser als A?** Dann hilft probly beim Übertragen.
2. **Steigt die Unsicherheit** im ETH-Modell (E0) und bei Sport (E1–E3) gegenüber simglucose?
   Dann erkennt probly, dass der Agent in unbekanntem Gelände ist.
3. **Hilft der Fallback dort?** Er kann nur so gut sein wie der BB-Regler mit geschätzten Patientenwerten.

---

## 5. Aufwand und Risiken

- **Aufwand:** etwa 2–3 Arbeitstage. Die meiste Zeit kosten Schritt 2 und Schritt 6.
- **Risiken:**
  - Die Patientenwerte (Schritt 4) sind geschätzt. Der Agent kann schon deshalb schlechter sein.
  - Es gibt wenige Parametersätze (ca. 9), also wenig Vielfalt.
  - ETH misst Plasma-Glukose, simglucose Unterhaut-Glukose. Ohne Verzögerung reagiert das ETH-CGM schneller als gewohnt.
  - Python-3.7-Code: Paketversionen und relative Pfade müssen evtl. angepasst werden.
  - Das Gleichungssystem kann bei sehr großen Boli oder starkem Sport steif werden. Dann `solve_ivp` mit `method="LSODA"` verwenden.
- **Noch nicht gelesen:**
  - `input_patient*.csv`: Einheiten und Auflösung der echten Insulin- und Sportdaten
  - `params_patient2–5.csv`, `params_T1D-V*.csv`
  - die Replay-Skripte
