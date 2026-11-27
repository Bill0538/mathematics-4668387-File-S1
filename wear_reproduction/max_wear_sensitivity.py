"""Maximum-wear-depth evaluation across the existing sensitivity analyses (Round 2 revision).

Uses only released aggregates and archived fits: Table 4 predictions, seedwise hard-PINN fits,
the duration/threshold/pressure-power scenarios, the ordered weight grid, the alternative
classifier and the mean-factor endpoints for undecidable hours (Table 8).
"""
from __future__ import annotations

import csv
import json

import numpy as np

from .common import OUT, PACKAGE, observations
from .exposure_sensitivity import ordered_weight_inputs
from .max_wear import max_wear, zone_rmse
from .revision_metrics import reference_fits
from .shutdown_sensitivity import clock_exposures

TABLE4 = ("hard_pinn_operating", "hard_pinn_pressure", "hard_pinn_two_level", "hard_pinn_three_level",
          "exact_three_level", "curvature_three_level", "shared_shape_three_level", "soft_pinn_three_level")


def scenario_ratios() -> list[tuple[str, str, float]]:
    cases = json.loads((PACKAGE / "data/revision_exposure_inputs.json").read_text())
    cases.extend(ordered_weight_inputs(cases))
    ratios = [(c["kind"], c["name"], c["exposure"][1] / c["exposure"][0]) for c in cases]
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    alternative = np.asarray(data["alternative_composite_classifier"]["E_24h"]) @ np.array([15 / 7, 10 / 7, 1.0])
    ratios.append(("alternative_classifier", "composite_24h", float(alternative[1] / alternative[0])))
    hours, exposures = clock_exposures()
    unknown = np.asarray(data["undecidable_hours_by_interval"])
    for clock, a in exposures.items():
        factor = a / hours
        ratios.append(("undecidable_hours", f"{clock}_lower", float(a[1] / (a[0] + unknown[0] * factor[0]))))
        ratios.append(("undecidable_hours", f"{clock}_recorded", float(a[1] / a[0])))
        ratios.append(("undecidable_hours", f"{clock}_upper", float((a[1] + unknown[1] * factor[1]) / a[0])))
    return ratios


def run() -> None:
    target = observations()[2]
    rows: list[dict[str, object]] = []
    stored = json.loads((PACKAGE / "predictions/station_metrics.json").read_text())["predictions_mm"]
    for name in TABLE4:
        rows.append({"analysis": "table4_archived", "case": name, "model": name, "ratio": None,
                     **zone_rmse(target, np.asarray(stored[name])), **max_wear(target, np.asarray(stored[name]))})
    runs = json.loads((PACKAGE / "predictions/hard_pinn_seedwise.json").read_text())["runs"]
    for forcing in ("operating", "three_level"):
        selected = [r for r in runs if r["forcing"] == forcing]
        for r in selected:
            p = np.asarray(r["prediction_mm"])
            rows.append({"analysis": "seedwise", "case": f"{forcing}_seed_{r['seed']}", "model": "hard_pinn",
                         "ratio": None, **zone_rmse(target, p), **max_wear(target, p)})
        mean = np.mean([r["prediction_mm"] for r in selected], axis=0)
        rows.append({"analysis": "seedwise", "case": f"{forcing}_ensemble", "model": "hard_pinn",
                     "ratio": None, **zone_rmse(target, mean), **max_wear(target, mean)})
    fits = reference_fits()
    for kind, name, ratio in scenario_ratios():
        for model, fit in fits.items():
            p = fit.predict(ratio)
            rows.append({"analysis": kind, "case": name, "model": model, "ratio": ratio,
                         **zone_rmse(target, p), **max_wear(target, p)})
    (OUT / "revision").mkdir(parents=True, exist_ok=True)
    with (OUT / "revision/max_wear_sensitivity_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"MAX_WEAR_SENSITIVITY_PASS rows={len(rows)}", flush=True)


if __name__ == "__main__":
    run()
