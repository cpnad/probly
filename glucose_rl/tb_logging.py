"""Übersichtliche TensorBoard-Ausgabe.

Die wichtigen Kurven bekommen verständliche deutsche Namen und stehen oben
(TensorBoard sortiert Gruppen alphabetisch, daher die Nummern 1-3).
Alle übrigen technischen Kurven landen gesammelt in "9 Details" ganz unten
oder werden mit ``details=False`` gar nicht erst in TensorBoard geschrieben.
Die CSV-Dateien (progress.csv, uncertainty_log.csv) enthalten immer alle Werte.
"""

from __future__ import annotations

from typing import Any

from stable_baselines3.common.logger import Logger, TensorBoardOutputFormat, make_output_format

# Originalname -> Anzeigename in TensorBoard
IMPORTANT = {
    # 1 Blutzucker: Wie gut regelt der Agent?
    "clinical/ep_tir_full_day": "1 Blutzucker/Zeit im Zielbereich über den ganzen Tag - Abbruch zählt als außerhalb (hoch = gut)",
    "clinical/ep_tir_70_180": "1 Blutzucker/Zeit im Zielbereich 70-180 der überlebten Zeit",
    "clinical/ep_time_below_70": "1 Blutzucker/Zeit unter 70 - Unterzucker (niedrig = gut)",
    "clinical/ep_time_below_54": "1 Blutzucker/Zeit unter 54 - schwerer Unterzucker (niedrig = gut)",
    "clinical/ep_time_above_180": "1 Blutzucker/Zeit über 180 - Überzucker (niedrig = gut)",
    "clinical/ep_mean_bg": "1 Blutzucker/Mittlerer Blutzucker mg-dL",
    # 2 Training: Lernt der Agent?
    "rollout/ep_len_mean": "2 Training/Episodenlänge (max 480 = ganzer Tag)",
    "uncertainty/env_reward_mean": "2 Training/Reward pro Schritt ohne Bonus (max 1)",
    # 3 Unsicherheit (probly)
    "uncertainty/unc_epistemic_mean": "3 Unsicherheit/Epistemisch - fehlendes Modellwissen",
    "uncertainty/unc_aleatoric_mean": "3 Unsicherheit/Aleatorisch - Rauschen",
    "uncertainty/fallback_mean": "3 Unsicherheit/Fallback-Anteil (BBController übernimmt)",
    "uncertainty/dyn_nll": "3 Unsicherheit/Vorhersagefehler des Modells (niedrig = gut)",
    "ensemble_q/epistemic_mean": "3 Unsicherheit/Q-Ensemble epistemisch (nur Ensemble-DQN)",
    "ensemble_q/q_std_mean": "3 Unsicherheit/Q-Ensemble Streuung der Q-Werte (nur Ensemble-DQN)",
}

DETAILS_GROUP = "9 Details"


def display_name(key: str, details: bool = True) -> str | None:
    if key in IMPORTANT:
        return IMPORTANT[key]
    if not details:
        return None
    return f"{DETAILS_GROUP}/{key.replace('/', ' - ')}"


class ReadableTensorBoardFormat(TensorBoardOutputFormat):
    def __init__(self, folder: str, details: bool = True) -> None:
        super().__init__(folder)
        self.details = details

    def write(self, key_values: dict[str, Any], key_excluded: dict[str, tuple[str, ...]], step: int = 0) -> None:
        kv: dict[str, Any] = {}
        ex: dict[str, tuple[str, ...]] = {}
        for key, value in key_values.items():
            name = display_name(key, self.details)
            if name is not None:
                kv[name] = value
                ex[name] = key_excluded.get(key, ())
        super().write(kv, ex, step)


def make_logger(folder: str, tensorboard_details: bool = True) -> Logger:
    formats = [make_output_format("stdout", folder), make_output_format("csv", folder)]
    formats.append(ReadableTensorBoardFormat(folder, details=tensorboard_details))
    return Logger(folder=folder, output_formats=formats)
