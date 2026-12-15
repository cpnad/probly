# Herkunft dieser Dateien

Unveränderte Auszüge aus dem T1D Exercise Model der ETH Zürich:

- Repository: https://gitlab.com/csb.ethz/t1d-exercise-model
- Stand: Commit `6bc0a4f6b728a274a51d271a79cb59c24848b19a` (8. März 2023), heruntergeladen am 15.12.2026
- Paper: Deichmann, Bachmann, Burckhardt, Pfister, Szinnai, Kaltenbach (2023). *New model of glucose-insulin regulation
  characterizes effects of physical activity and facilitates personalized treatment evaluation in children and adults
  with type 1 diabetes.* PLOS Computational Biology 19(2). https://doi.org/10.1371/journal.pcbi.1010289

Lizenzen:

- Code (`functions/`): BSD-3-Clause, siehe `LICENSE`.
- Patientendaten (`data_patients/`): stammen vom Universitäts-Kinderspital beider Basel (UKBB), veröffentlicht in
  Bachmann et al. (2016), Diabetes Care 39(7), https://doi.org/10.2337/dc16-0411. Laut ETH-Repository unter
  CC BY-NC 4.0, also nur nicht-kommerziell nutzbar und mit Quellenangabe.

Übernommen wurden nur die Dateien, die `glucose_rl/eth` braucht:

| Datei | Wofür |
|---|---|
| `functions/PAmodel.py` | Gleichungssystem `PA_glc_model` |
| `functions/compute_Ra.py` | Mahlzeiten-Glukose im Blut (Ra) |
| `functions/compute_ub.py`, `functions/bolus_calc.py` | werden von `PAmodel.py` importiert |
| `parameters/params_*.csv` | Parametersätze (Standardperson, T1D-V1–V3, Patient 1–5) und Insulinkinetik |
| `data_patients/info_patient*_day1.csv` | Gewicht, Gb und Ib der Patienten 1–5 (Tag 1) |

Nicht übernommen: Kalibrierungsdaten (`data/`), Messverläufe der Patienten, Plot- und Beispielskripte.
