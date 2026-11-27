"""Hypothetical shutdown-misclassification stress test (Round 2 revision).

The unrecorded periods are the mill's dispatch-scheduled shutdowns. This module does not
change that record; it adds a fixed number of hypothetical operating hours to the
calibration and/or evaluation interval and recomputes the effective exposure ratio
rho = (A2 + dA2) / (A1 + dA1) for each clock. The spatial fits are the archived
normalized fits (b, u = K A1) of Theorem 5 and Proposition 7, so predictions follow
b + u (1 + rho). The physical coefficient K = u / (A1 + dA1) is recomputed rather than held
fixed, and the forward wear-margin times are rescaled accordingly.
"""
from __future__ import annotations

import json
from typing import Final

import numpy as np

from .common import OUT, PACKAGE, observations
from .exposure_sensitivity import write_csv
from .margin_life import crossing_time
from .max_wear import max_wear, zone_rmse
from .revision_metrics import reference_fits

SCENARIOS: Final = {"baseline": (0.0, 0.0), "S1": (0.0, 24.0), "S2": (0.0, 72.0),
                    "S3": (0.0, 120.0), "S4": (24.0, 0.0), "S5": (24.0, 24.0)}
UNRECORDED_SHUTDOWN_HOURS: Final = (24.0, 85 * 24.0)
CLOCKS: Final = ("operating", "pressure", "two_level", "three_level")
W_HIGH: Final = {"operating": 1.0, "pressure": 1.0, "two_level": 10 / 7, "three_level": 15 / 7}


def clock_exposures() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    hours = np.diff(data["operating_hours_cumulative"])
    exposures = {}
    for clock in CLOCKS:
        reduction = data["hard_fit_floating_point_reductions"][clock]
        first = reduction["training_exposure"]
        exposures[clock] = np.array([first, reduction["total_exposure"] - first])
    return hours, exposures


def added_factor(composition: str, clock: str, interval: int, hours: np.ndarray,
                 exposure: np.ndarray) -> float:
    if composition == "interval_mean":
        return float(exposure[interval] / hours[interval])
    if composition == "ordinary_reference_pressure":
        return 1.0
    if composition == "highest_severity_reference_pressure":
        return W_HIGH[clock]
    raise ValueError(composition)


def run() -> list[dict[str, object]]:
    target = observations()[2]
    fits = reference_fits()
    hours, exposures = clock_exposures()
    hard = fits["hard_pinn"]
    rows: list[dict[str, object]] = []
    for composition in ("interval_mean", "ordinary_reference_pressure",
                        "highest_severity_reference_pressure"):
        for scenario, added in SCENARIOS.items():
            if any(a > cap for a, cap in zip(added, UNRECORDED_SHUTDOWN_HOURS)):
                raise ValueError("hypothetical hours exceed the unrecorded shutdown time")
            for clock in CLOCKS:
                a = exposures[clock]
                delta = np.array([added[j] * added_factor(composition, clock, j, hours, a)
                                  for j in range(2)])
                new = a + delta
                ratio = float(new[1] / new[0])
                margin_scale = float(new[0] / a[0])
                for model, fit in fits.items():
                    prediction = fit.predict(ratio)
                    rows.append({"composition": composition, "scenario": scenario,
                                 "added_calibration_h": added[0], "added_evaluation_h": added[1],
                                 "clock": clock, "model": model,
                                 "A1": float(a[0]), "A2": float(a[1]),
                                 "dA1": float(delta[0]), "dA2": float(delta[1]),
                                 "ratio": ratio, "coefficient_scale": float(a[0] / new[0]),
                                 "margin_time_scale": margin_scale,
                                 **zone_rmse(target, prediction), **max_wear(target, prediction)})
    life = []
    for composition in ("interval_mean", "highest_severity_reference_pressure"):
        for scenario, added in SCENARIOS.items():
            a = exposures["three_level"]
            delta = [added[j] * added_factor(composition, "three_level", j, hours, a) for j in range(2)]
            future_mix = (a[1] + delta[1]) / (hours[1] + added[1])
            for limit in (60.0, 70.0):
                times = []
                for seed_u in seed_increments():
                    rate = np.maximum(seed_u, 0) / (a[0] + delta[0]) * future_mix
                    times.append(crossing_time(target, rate, limit))
                life.append({"composition": composition, "scenario": scenario, "limit_mm": limit,
                             "future_mix": "repeat_interval_2",
                             "first_crossing_min_h": min(times), "first_crossing_max_h": max(times)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "revision").mkdir(exist_ok=True)
    payload = {"scenarios_hours": SCENARIOS, "unrecorded_shutdown_hours_cap": UNRECORDED_SHUTDOWN_HOURS,
               "compositions": {
                   "interval_mean": "added hours enter at the interval's recorded mean exposure per active hour",
                   "ordinary_reference_pressure": "pressure ratio 1 and ordinary regime (factor 1)",
                   "highest_severity_reference_pressure": "pressure ratio 1 and the highest weight of each clock"},
               "rows": rows, "margin_life": life}
    (OUT / "revision/shutdown_sensitivity.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_csv(OUT / "revision/shutdown_sensitivity_results.csv", rows)
    write_csv(OUT / "revision/shutdown_margin_life.csv", life)
    print(f"SHUTDOWN_SENSITIVITY_PASS rows={len(rows)} life_rows={len(life)}", flush=True)
    return rows


def seed_increments() -> list[np.ndarray]:
    runs = json.loads((PACKAGE / "predictions/hard_pinn_seedwise.json").read_text())["runs"]
    a1 = json.loads((PACKAGE / "data/exposure_rows.json").read_text())[
        "hard_fit_floating_point_reductions"]["three_level"]["training_exposure"]
    return [np.asarray(r["K_mm_per_active_hour"]) * a1 for r in runs if r["forcing"] == "three_level"]


if __name__ == "__main__":
    run()
