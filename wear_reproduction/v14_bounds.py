"""Exposure-ratio bounds when record gaps are shutdowns, and hard-PINN errors at those bounds."""
import json

import numpy as np

from .clocks import cumulative
from .common import OUT, PACKAGE, observations

clocks = cumulative()
data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
UNDECIDABLE_HOURS = data["undecidable_hours_by_interval"]
operating = np.diff(clocks["operating"])
rates = {k: {"pressure_hours": float(np.diff(clocks["pressure"])[i]),
             "active_hours": float(operating[i]),
             "acceleration": float(np.diff(clocks["three_level"])[i] / operating[i])}
         for i, k in enumerate(("interval_1", "interval_2"))}
target = observations()[2]
runs = json.loads((OUT / "results/rev/r1_runs.json").read_text())["runs"]
factors = {
    "operating": (1.0, 1.0),
    "pressure": tuple(rates[k]["pressure_hours"] / rates[k]["active_hours"] for k in ("interval_1", "interval_2")),
    "three_level": tuple(rates[k]["acceleration"] for k in ("interval_1", "interval_2")),
}
result = {"undecidable_hours": UNDECIDABLE_HOURS, "bounds": {}}
for clock, (f1, f2) in factors.items():
    c = clocks[clock]
    a1, a2 = c[1] - c[0], c[2] - c[1]
    ratios = {"lower": a2 / (a1 + UNDECIDABLE_HOURS[0] * f1), "recorded": a2 / a1,
              "upper": (a2 + UNDECIDABLE_HOURS[1] * f2) / a1}
    chosen = [r for r in runs if r["forcing"] == clock and r["variant"] == "hard" and r.get("shift_hours", 0) == 0]
    prediction = np.mean([np.array(r["prediction_mm"]) for r in chosen], axis=0)
    b = np.mean([np.array(r["b_mm"]) for r in chosen], axis=0)
    u = (prediction - b) / (1 + ratios["recorded"])
    result["bounds"][clock] = {}
    for name, rho in ratios.items():
        error = b + u * (1 + rho) - target
        result["bounds"][clock][name] = {"rho": rho, "main_zone_rmse_mm": float(np.sqrt(np.mean(error[:, 3:6] ** 2))),
                                         "all_station_rmse_mm": float(np.sqrt(np.mean(error ** 2)))}
(OUT / "v14_bounds.json").write_text(json.dumps(result, indent=1))
for clock, row in result["bounds"].items():
    print(clock, {k: (round(v["rho"], 3), round(v["main_zone_rmse_mm"], 2), round(v["all_station_rmse_mm"], 2)) for k, v in row.items()})
