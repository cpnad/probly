"""ETH T1D Exercise Model als zweiter Simulator (Sport-Tests). Wird nur geladen, wenn ``simulator: eth`` gewählt ist.

Anleitung und Annahmen: docs/ETH_T1D_Exercise_Integration.md
"""

from .env import SPORT_CONDITIONS, ETHGlucoseEnv
from .patients import ETH_ALL, ETH_ADULTS, ETH_CHILDREN, build_patient, expand_eth_patients

__all__ = [
    "ETHGlucoseEnv",
    "SPORT_CONDITIONS",
    "ETH_ALL",
    "ETH_ADULTS",
    "ETH_CHILDREN",
    "build_patient",
    "expand_eth_patients",
]
