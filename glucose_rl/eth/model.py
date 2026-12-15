"""Zugriff auf das ETH-Modell (Code unverändert in ``third_party/eth_t1d``).

Der ETH-Code importiert sich selbst als ``functions.*`` und liest Dateien über relative Pfade. Deshalb wird der
Ordner hier nur für den Import kurz in ``sys.path`` gelegt, und Parameterdateien werden mit vollem Pfad gelesen.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ETH_ROOT = Path(__file__).resolve().parent / "third_party" / "eth_t1d"


def _import_eth():
    root = str(ETH_ROOT)
    sys.path.insert(0, root)
    try:
        from functions.compute_Ra import compute_Ra
        from functions.PAmodel import PA_glc_model
    finally:
        sys.path.remove(root)
    return PA_glc_model, compute_Ra


PA_glc_model, compute_Ra = _import_eth()

# Zustand des ETH-Modells (14 Werte), Reihenfolge wie in PA_glc_model
STATE_NAMES = ("x1", "x2", "I", "X", "Q1", "Q2", "Y", "Z", "rGU", "rGP", "tPA", "PAint", "rdepl", "th")

# Aktivitätszählwerte (counts/min) aus fullday_simulations.py
AC_INTENSITY = {0.0: 0.0, 0.3: 2095.0, 0.6: 4317.0, 0.9: 6539.0}


def read_params(filename: str) -> dict[str, float]:
    """Parameterdatei im ETH-Format lesen (``name;wert``, kein Header)."""
    path = ETH_ROOT / "parameters" / filename
    table = pd.read_csv(path, header=None, dtype={0: str}, delimiter=";").set_index(0).squeeze()
    return {str(k): float(v) for k, v in table.to_dict().items()}


def read_patient_info(index: int, day: int = 1) -> dict[str, float]:
    """Gewicht w [kg], Gb [mg/dl], Ib [µU/ml] und G0 eines Patienten aus ``data_patients``."""
    row = pd.read_csv(ETH_ROOT / "data_patients" / f"info_patient{index}_day{day}.csv").iloc[0]
    return {k: float(row[k]) for k in ("w", "Gb", "Ib", "G0")}
