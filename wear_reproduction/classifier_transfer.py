"""Original alternative-classifier clock transfer, using published interval exposures."""
import json
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .common import OUT, PACKAGE, exact_fit, observations, save_json
from .rev_evaluate import shared_shape

Array = NDArray[np.float64]

class Metric(TypedDict):
    main_zone_rmse_mm: float
    main_zone_mae_mm: float
    main_zone_mape_percent: float
    main_zone_bias_mm: float
    maximum_depth_rmse_mm: float
    all_station_rmse_mm: float
    outer_rmse_mm: float
    mae_mm: float
    mape_percent: float
    bias_mm: float
    r2: float


def metrics(prediction: Array, target: Array) -> Metric:
    """Match station_rmse.py's spatial masks and rotation_v5.py's pooled errors."""
    error = prediction - target
    zone = error[:, 3:6]
    return {"main_zone_rmse_mm": float(np.sqrt(np.mean(zone**2))),
            "main_zone_mae_mm": float(np.mean(np.abs(zone))),
            "main_zone_mape_percent": float(100 * np.mean(np.abs(zone) / target[:, 3:6])),
            "main_zone_bias_mm": float(zone.mean()),
            "maximum_depth_rmse_mm": float(np.sqrt(np.mean((prediction.max(1) - target.max(1))**2))),
            "all_station_rmse_mm": float(np.sqrt(np.mean(error**2))),
            "outer_rmse_mm": float(np.sqrt(np.mean(np.concatenate((error[:, :3], error[:, 6:]), 1)**2))),
            "mae_mm": float(np.abs(error).mean()),
            "mape_percent": float(100 * np.mean(np.abs(error) / target)),
            "bias_mm": float(error.mean()),
            "r2": float(1 - np.sum(error**2) / np.sum((target - target.mean())**2))}


def main() -> None:
    readings = observations()
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    E = np.array(data["main_pressure_classifier"]["event_window_hours"]["24"])
    alternative = np.array(data["alternative_composite_classifier"]["E_24h"])
    weights = np.array([15 / 7, 10 / 7, 1.])
    main_clock = np.r_[0., np.cumsum(E @ weights)]
    cumulative = np.r_[0., np.cumsum(alternative @ weights)]
    chosen = sorted([r for r in json.loads((OUT / "results/rev/r1_runs.json").read_text())["runs"]
                     if r["forcing"] == "three_level"], key=lambda r: r["seed"])
    coefficients = [(np.array(r["b_mm"]),
                     (np.array(r["prediction_mm"]) - np.array(r["b_mm"])) /
                     (main_clock[2] / main_clock[1])) for r in chosen]
    fraction = float(cumulative[2] / cumulative[1])
    fits = {"exact": exact_fit(readings[:2]), "curvature": exact_fit(readings[:2], .025),
            "shared_shape": shared_shape(readings[:2])}
    scores = {name: metrics(fit.b + fit.d * fraction, readings[2]) for name, fit in fits.items()}
    scores["hard_pinn"] = metrics(np.mean([b + u * fraction for b, u in coefficients], axis=0), readings[2])
    save_json("classifier_transfer.json", {"rho": fraction - 1, "metrics": scores})
    print("CLASSIFIER_TRANSFER_PASS", scores["hard_pinn"]["main_zone_rmse_mm"], flush=True)


if __name__ == "__main__":
    main()
