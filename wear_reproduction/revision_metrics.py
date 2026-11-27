"""Fixed spatial fits and descriptive errors for the revision analyses."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TypedDict

import numpy as np

from .common import PACKAGE, Fit, FloatArray, exact_fit, observations
from .rev_evaluate import shared_shape


class ErrorRow(TypedDict):
    model: str
    group: str
    seed: str
    n: int
    rmse_mm: float
    mae_mm: float
    bias_mm: float


def reference_fits() -> Mapping[str, Fit]:
    readings = observations()
    runs = json.loads((PACKAGE / "predictions/hard_pinn_seedwise.json").read_text())["runs"]
    selected = [r for r in runs if r["forcing"] == "operating"]
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    a1 = data["hard_fit_floating_point_reductions"]["operating"]["training_exposure"]
    anchors = np.mean([r["b_mm"] for r in selected], axis=0)
    increments = np.mean([np.asarray(r["K_mm_per_active_hour"]) * a1 for r in selected], axis=0)
    return {
        "exact": exact_fit(readings[:2]),
        "curvature": exact_fit(readings[:2], 0.025),
        "shared_shape": shared_shape(readings[:2]),
        "hard_pinn": Fit(anchors, increments),
    }


def error_rows(target: FloatArray, prediction: FloatArray, model: str) -> list[ErrorRow]:
    error = prediction - target
    groups = {"all": error.ravel(), "main": error[:, 3:6].ravel(),
              "outer": np.concatenate((error[:, :3], error[:, 6:]), axis=1).ravel()}
    groups.update({f"roller_{r + 1}_all": error[r] for r in range(3)})
    groups.update({f"roller_{r + 1}_main": error[r, 3:6] for r in range(3)})
    groups.update({f"roller_{r + 1}_outer": np.r_[error[r, :3], error[r, 6:]] for r in range(3)})
    groups.update({f"station_{j + 1}": error[:, j] for j in range(10)})
    groups.update({f"roller_{r + 1}_station_{j + 1}": error[r:r + 1, j]
                   for r in range(3) for j in range(10)})
    return [ErrorRow(model=model, group=name, seed="ensemble", n=values.size,
                    rmse_mm=float(np.sqrt(np.mean(values ** 2))),
                    mae_mm=float(np.mean(np.abs(values))), bias_mm=float(np.mean(values)))
            for name, values in groups.items()]


def archived_error_rows() -> list[ErrorRow]:
    target = observations()[2]
    stored = json.loads((PACKAGE / "predictions/station_metrics.json").read_text())
    rows: list[ErrorRow] = []
    for name, prediction in stored["predictions_mm"].items():
        rows.extend(error_rows(target, np.asarray(prediction), name))
    runs = json.loads((PACKAGE / "predictions/hard_pinn_seedwise.json").read_text())["runs"]
    for run in runs:
        scores = error_rows(target, np.asarray(run["prediction_mm"]), f"hard_pinn_{run['forcing']}")
        for row in scores:
            row["seed"] = str(run["seed"])
        rows.extend(scores)
    return rows
