"""Station-wise Inspection-3 errors over the three rollers for every forward model."""
import json

import numpy as np

from .clocks import cumulative
from .common import OUT, PACKAGE, exact_fit, observations
from .rev_evaluate import shared_shape

CLOCKS = cumulative()
ALPHA_MATCHED = 0.01 * 60 / 24

readings = observations()
prefix, target = np.stack((readings[0], readings[1])), readings[2]
fits = {"exact": exact_fit(prefix), "curvature": exact_fit(prefix, ALPHA_MATCHED), "shared_shape": shared_shape(prefix)}
predictions = {}
for clock in ("calendar", "operating", "pressure", "two_level", "three_level"):
    c = CLOCKS[clock]
    factor = (c[2] - c[0]) / (c[1] - c[0])
    for name, fit in fits.items():
        predictions[f"{name}_{clock}"] = fit.b + fit.d * factor
runs = json.loads((OUT / "results/rev/r1_runs.json").read_text())["runs"]
for forcing in ("operating", "pressure", "two_level", "three_level"):
    for variant in ("hard", "soft"):
        chosen = [np.array(r["prediction_mm"]) for r in runs
                  if r["forcing"] == forcing and r["variant"] == variant and r.get("shift_hours", 0) == 0]
        if chosen:
            predictions[f"{variant}_pinn_{forcing}"] = np.mean(chosen, axis=0)
        elif variant == "soft":
            # Stored soft outputs are rescored, not reproduced from interval totals.
            stored = json.loads((PACKAGE / "predictions/station_metrics.json").read_text())
            predictions[f"soft_pinn_{forcing}"] = np.array(stored["predictions_mm"][f"soft_pinn_{forcing}"])

errors = {name: p - target for name, p in predictions.items()}
station_rmse = {name: np.sqrt(np.mean(e**2, axis=0)) for name, e in errors.items()}
names = list(station_rmse)
table = np.array([station_rmse[n] for n in names])
best = [names[i] for i in table.argmin(axis=0)]
deepest = target.argmax(axis=1)
result = {
    "models": names,
    "station_rmse_mm": {n: station_rmse[n].tolist() for n in names},
    "station_bias_mm": {n: errors[n].mean(axis=0).tolist() for n in names},
    "best_model_per_station": best,
    "wins": {n: best.count(n) for n in names},
    "mean_rank": {n: float(np.mean(np.argsort(np.argsort(table, axis=0), axis=0)[i] + 1)) for i, n in enumerate(names)},
    "pooled_rmse_mm": {n: float(np.sqrt(np.mean(errors[n] ** 2))) for n in names},
    "deepest_station_per_roller": (deepest + 1).tolist(),
    "deepest_station_abs_error_mm": {n: [float(abs(errors[n][r, deepest[r]])) for r in range(3)] for n in names},
}
main = slice(3, 6)
result["main_zone_rmse_mm"] = {n: float(np.sqrt(np.mean(errors[n][:, main] ** 2))) for n in names}
result["max_wear_error_mm"] = {n: (predictions[n].max(axis=1) - target.max(axis=1)).tolist() for n in names}
result["max_wear_rmse_mm"] = {n: float(np.sqrt(np.mean(np.square(result["max_wear_error_mm"][n])))) for n in names}
result["main_zone_mae_mm"] = {n: float(np.mean(np.abs(errors[n][:, main]))) for n in names}
result["main_zone_mape_percent"] = {n: float(100 * np.mean(np.abs(errors[n][:, main]) / target[:, main])) for n in names}
result["main_zone_bias_mm"] = {n: float(np.mean(errors[n][:, main])) for n in names}
result["outer_rmse_mm"] = {n: float(np.sqrt(np.mean(np.concatenate([errors[n][:, :3], errors[n][:, 6:]], axis=1) ** 2))) for n in names}
result["main_zone_measured_mean_mm"] = float(target[:, main].mean())
result["predictions_mm"] = {n: predictions[n].tolist() for n in names}
result["target_mm"] = target.tolist()
(OUT / "station_rmse.json").write_text(json.dumps(result, indent=1))
print("main zone (stations 4-6) RMSE and max-wear error per roller")
for n in sorted(names, key=lambda m: result["main_zone_rmse_mm"][m]):
    print(f"{n:24s} zone {result['main_zone_rmse_mm'][n]:5.2f}  max-wear err " + " ".join(f"{v:6.2f}" for v in result["max_wear_error_mm"][n]) + f"  rmse {result['max_wear_rmse_mm'][n]:5.2f}")
print("station " + " ".join(f"{j:>6d}" for j in range(1, 11)))
for n in names:
    print(f"{n:24s} " + " ".join(f"{v:6.2f}" for v in station_rmse[n]) + f"  pooled {result['pooled_rmse_mm'][n]:.2f}  rank {result['mean_rank'][n]:.1f}")
print("best", best)
print("deepest stations", result["deepest_station_per_roller"])
for n in names:
    print(f"{n:24s} deepest |err| " + " ".join(f"{v:5.2f}" for v in result["deepest_station_abs_error_mm"][n]))
