"""Maximum-wear-depth metrics for Inspection-3 predictions (Round 2 revision).

Each roller's predicted maximum and measured maximum are taken over all ten stations,
wherever each occurs. Errors are predicted minus measured. Underprediction is the positive
part of measured minus predicted. Ensemble predictions are averaged over seeds at each
station before the maximum is taken.
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np

from .common import FloatArray

MAIN = slice(3, 6)


class MaxWearRow(TypedDict):
    max_wear_rmse_mm: float
    roller_1_max_error_mm: float
    roller_2_max_error_mm: float
    roller_3_max_error_mm: float
    max_underprediction_mm: float
    set_max_error_mm: float
    set_max_underprediction_mm: float
    main_zone_max_wear_rmse_mm: float
    predicted_max_station_r1: int
    predicted_max_station_r2: int
    predicted_max_station_r3: int


def max_wear(target: FloatArray, prediction: FloatArray) -> MaxWearRow:
    target, prediction = np.asarray(target, float), np.asarray(prediction, float)
    if target.shape != (3, 10) or prediction.shape != (3, 10):
        raise ValueError("Expected (roller, station) arrays of shape (3, 10)")
    if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
        raise ValueError("Cannot score nonfinite depths")
    roller = prediction.max(axis=1) - target.max(axis=1)
    main = prediction[:, MAIN].max(axis=1) - target[:, MAIN].max(axis=1)
    set_error = float(prediction.max() - target.max())
    stations = prediction.argmax(axis=1) + 1
    return MaxWearRow(
        max_wear_rmse_mm=float(np.sqrt(np.mean(roller ** 2))),
        roller_1_max_error_mm=float(roller[0]),
        roller_2_max_error_mm=float(roller[1]),
        roller_3_max_error_mm=float(roller[2]),
        max_underprediction_mm=float(np.max(np.maximum(-roller, 0.0))),
        set_max_error_mm=set_error,
        set_max_underprediction_mm=float(max(-set_error, 0.0)),
        main_zone_max_wear_rmse_mm=float(np.sqrt(np.mean(main ** 2))),
        predicted_max_station_r1=int(stations[0]),
        predicted_max_station_r2=int(stations[1]),
        predicted_max_station_r3=int(stations[2]),
    )


def zone_rmse(target: FloatArray, prediction: FloatArray) -> dict[str, float]:
    error = np.asarray(prediction, float) - np.asarray(target, float)
    outer = np.concatenate((error[:, :3], error[:, 6:]), axis=1)
    return {"main_rmse_mm": float(np.sqrt(np.mean(error[:, MAIN] ** 2))),
            "all_rmse_mm": float(np.sqrt(np.mean(error ** 2))),
            "outer_rmse_mm": float(np.sqrt(np.mean(outer ** 2)))}
