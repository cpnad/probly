"""ETH-Patienten: Modellparameter und daraus abgeleitete Therapiewerte (Basalrate, TDI, CR, CF, Alter).

Patienten:
    eth_standard          Standardperson aus fullday_simulations.py (70 kg, Gb 120, Ib 12)
    eth_T1D-V1/-V2/-V3    an Romeres-Studien angepasste Parametersätze; Basalwerte wie die Standardperson.
                          V1 ist bis auf die Parameter für hohe Intensität identisch mit der Standardperson
                          (gleiche Ergebnisse ohne Sport und bis 60 % VO2max) und ist deshalb nicht in "eth_all".
    eth_patient1 ... 5    Kinder aus den Basler Daten (Gewicht, Gb, Ib von Tag 1)

Therapiewerte (der Agent sieht CR, CF, TDI und Alter in jeder Beobachtung, das ETH-Modell kennt sie nicht):
    Basalrate  so eingestellt, dass der Blutzucker in Ruhe, ohne Mahlzeit, bei ``target_bg`` (120 mg/dl) bleibt.
               Bei Gb = 120 ist das genau die ETH-Basalrate ``compute_ub(Ib)``. Bei den Kindern liegt das
               angepasste Gb teils weit weg von 120 (z. B. 60,7); ohne Anpassung würde schon die Basalrate allein
               in Unter- oder Überzucker führen. Entspricht der simglucose-Logik "Basal hält den Ruhewert".
    TDI        ≈ 2 x Basal pro Tag (Faustregel: Basal ≈ 50 % der Tagesdosis)
    CR         = 500 / TDI  [g/U]     (500er-Regel)
    CF         = 1800 / TDI [mg/dl/U] (1800er-Regel)
    Alter      Kinder 10 Jahre, Erwachsene 40 Jahre (geschätzt, die Daten nennen kein Alter)

Hohe Intensität: Ist sie für einen Parametersatz nicht kalibriert (q3h = q4h = q5 = 0: Patienten 1-5, T1D-V1, -V2),
werden q3h, q4h und q5 der Standardperson übernommen. Sonst teilt das ETH-Modell bei hoher Intensität 0 durch 0.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import read_params, read_patient_info

HIGH_INTENSITY_KEYS = ("q3h", "q4h", "q5")
TARGET_BG = 120.0  # mg/dl, Ruhewert, auf den die Basalrate eingestellt wird
_STANDARD_BASAL = {"w": 70.0, "Gb": 120.0, "Ib": 12.0}  # fullday_simulations.py


@dataclass(frozen=True)
class ETHPatient:
    name: str
    params: dict
    params_ins: dict
    weight: float  # kg
    Gb: float  # mg/dl, Modellparameter
    Ib: float  # µU/ml, Modellparameter
    age: float
    basal_rate: float  # U/min, hält BG in Ruhe bei TARGET_BG
    I_ss: float  # µU/ml, Plasma-Insulin bei dieser Basalrate
    X_ss: float  # Insulinwirkung bei dieser Basalrate
    TDI: float
    CR: float
    CF: float

    @property
    def quest(self) -> "Quest":
        return Quest(CR=self.CR, CF=self.CF, TDI=self.TDI, Age=self.age)


@dataclass(frozen=True)
class Quest:
    """Gleiche Felder wie eine Zeile der simglucose-Tabelle Quest.csv."""

    CR: float
    CF: float
    TDI: float
    Age: float


def _definitions() -> dict[str, tuple[str, dict, float]]:
    defs = {
        "eth_standard": ("params_standard.csv", _STANDARD_BASAL, 40.0),
        "eth_T1D-V1": ("params_T1D-V1.csv", _STANDARD_BASAL, 40.0),
        "eth_T1D-V2": ("params_T1D-V2.csv", _STANDARD_BASAL, 40.0),
        "eth_T1D-V3": ("params_T1D-V3.csv", _STANDARD_BASAL, 40.0),
    }
    for i in range(1, 6):
        defs[f"eth_patient{i}"] = (f"params_patient{i}.csv", read_patient_info(i, day=1), 10.0)
    return defs


def build_patient(name: str, target_bg: float = TARGET_BG) -> ETHPatient:
    defs = _definitions()
    if name not in defs:
        raise ValueError(f"Unbekannter ETH-Patient: {name!r} (vorhanden: {', '.join(defs)})")
    param_file, basal, age = defs[name]
    params = read_params(param_file)
    params_ins = read_params("params_insulin.csv")
    if params["q4h"] == 0:
        # Hohe Intensität ist für diesen Parametersatz nicht kalibriert (q3h = q4h = q5 = 0). Das Originalmodell
        # rechnet dann ab ca. 85 % VO2max q3/q4 = 0/0 und liefert NaN. Werte der Standardperson übernehmen.
        standard = read_params("params_standard.csv")
        params.update({k: standard[k] for k in HIGH_INTENSITY_KEYS})
    weight, Gb, Ib = basal["w"], basal["Gb"], basal["Ib"]

    # Ruhe-Gleichgewicht von Q1: (p1 + X) * G = (p1 + Xb) * Gb  ->  X für G = target_bg
    p1, p2, p3 = params["p1"], params["p2"], params["p3"]
    Xb = p3 / p2 * Ib
    X_ss = (p1 + Xb) * Gb / target_bg - p1
    if X_ss <= 0:
        raise ValueError(f"{name}: Ruhewert {target_bg} mg/dl ist mit Basalinsulin nicht erreichbar")
    I_ss = X_ss * p2 / p3
    k2, k3, k4, Vi = params_ins["k2"], params_ins["k3"], params_ins["k4"], params_ins["Vi"]
    ub = I_ss * (k2 + k3) / k2 * (k4 * Vi * weight)  # µU/min, wie compute_ub
    basal_rate = ub / 1e6  # U/min

    TDI = 2.0 * basal_rate * 1440.0
    return ETHPatient(
        name=name,
        params=params,
        params_ins=params_ins,
        weight=weight,
        Gb=Gb,
        Ib=Ib,
        age=age,
        basal_rate=basal_rate,
        I_ss=I_ss,
        X_ss=X_ss,
        TDI=TDI,
        CR=500.0 / TDI,
        CF=1800.0 / TDI,
    )


ETH_ADULTS = ["eth_standard", "eth_T1D-V2", "eth_T1D-V3"]
ETH_CHILDREN = [f"eth_patient{i}" for i in range(1, 6)]
ETH_ALL = ETH_ADULTS + ETH_CHILDREN
_GROUPS = {"eth_all": ETH_ALL, "eth_adults": ETH_ADULTS, "eth_children": ETH_CHILDREN}


def expand_eth_patients(spec: str | list[str]) -> list[str]:
    """Namen oder Gruppen ("eth_all", "eth_adults", "eth_children") auflösen."""
    items = [spec] if isinstance(spec, str) else list(spec)
    result: list[str] = []
    for item in items:
        for n in _GROUPS.get(item, [item]):
            if n not in _definitions():
                raise ValueError(f"Unbekannter ETH-Patient: {n!r} (vorhanden: {', '.join(_definitions())} oder {', '.join(_GROUPS)}). Mit simulator: eth müssen env.patients ETH-Patienten sein.")
            if n not in result:
                result.append(n)
    return result
