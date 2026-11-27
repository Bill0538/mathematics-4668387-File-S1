"""Vendored original field scoring kernel."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]

class ExperimentInputError(ValueError):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class Metrics:
    n: int
    mse_mm2: float
    rmse_mm: float
    mae_mm: float
    bias_mm: float
    maximum_absolute_error_mm: float



def calculate_metrics(observed: Vector, predicted: Vector) -> Metrics:
    if observed.shape != predicted.shape or observed.size == 0:
        raise ExperimentInputError("Nonempty prediction and observation shapes must match")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ExperimentInputError("Cannot score nonfinite predictions or measurements")
    error = predicted - observed
    mse = float(np.mean(error**2))
    return Metrics(observed.size, mse, mse**0.5, float(np.mean(np.abs(error))),
                   float(np.mean(error)), float(np.max(np.abs(error))))
