import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .clocks import exposures
from .common import OUT, exact_fit, observations
from .rev_evaluate import shared_shape
from .rev_pinn import SEEDS, Problem, problem_for, train

FOLDS = {"forecast": (0, 1, 2), "interpolation": (0, 2, 1), "backcast": (1, 2, 0)}
CLOCKS = ("calendar", "operating", "pressure", "two_level", "three_level")
ALPHA_MATCHED = 0.01 * 60 / 24


def metrics(prediction, target):
    error = (prediction - target).ravel()
    target = target.ravel()
    return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(np.abs(error))),
            "mape": float(100 * np.mean(np.abs(error) / target)), "bias": float(np.mean(error)),
            "r2": float(1 - np.sum(error**2) / np.sum((target - target.mean())**2))}


def cumulative():
    exp = exposures()
    return {name: np.array([0.0, v[0], v.sum()]) for name, v in exp.items() if name in CLOCKS}


def fraction(clock, i, j, k):
    return (clock[k] - clock[i]) / (clock[j] - clock[i])


def hard_job(spec):
    i, j, seed = spec
    readings = observations()
    template = problem_for("operating")
    problem = Problem(np.stack((readings[i], readings[j])), template.forcing, template.hours, template.a1)
    _, run = train(problem, seed, True, 1.0, 5000)
    b = np.array(run["b_mm"])
    u = np.array(run["K_mm_per_active_hour"]) * run["training_forcing_integral_hours"]
    return (i, j, seed), b, u, run["training_mse_mm2"]


def main():
    readings = observations()
    clocks = cumulative()
    specs = [(i, j, s) for (i, j, _) in FOLDS.values() for s in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        hard = {key: (b, u, mse) for key, b, u, mse in pool.map(hard_job, specs)}
    result = {"folds": {}, "pooled": {}, "clocks": {k: v.tolist() for k, v in clocks.items()},
              "alpha_matched": ALPHA_MATCHED, "seeds": list(SEEDS)}
    pooled = {}
    for fold, (i, j, k) in FOLDS.items():
        prefix = np.stack((readings[i], readings[j]))
        target = readings[k]
        fits = {"exact": exact_fit(prefix), "curvature_matched": exact_fit(prefix, ALPHA_MATCHED),
                "curvature_alpha1": exact_fit(prefix, 1.0), "shared_shape": shared_shape(prefix)}
        block = {"fractions": {c: float(fraction(clocks[c], i, j, k)) for c in CLOCKS}}
        predictions = {}
        for c in CLOCKS:
            f = fraction(clocks[c], i, j, k)
            for name, fit in fits.items():
                predictions[f"{name}_{c}"] = fit.b + fit.d * f
            seeds = [hard[(i, j, s)] for s in SEEDS]
            seed_predictions = [b + u * f for b, u, _ in seeds]
            predictions[f"hard_pinn_{c}"] = np.mean(seed_predictions, axis=0)
            block[f"hard_pinn_{c}_seed_rmse"] = [metrics(p, target)["rmse"] for p in seed_predictions]
        block["hard_pinn_training_mse_mm2"] = [hard[(i, j, s)][2] for s in SEEDS]
        t = clocks["calendar"]
        rate = np.maximum(np.log(readings[j] / readings[i]) / (t[j] - t[i]), 0.0)
        predictions["exponential_calendar"] = readings[i] * np.exp(rate * (t[k] - t[i]))
        predictions["persistence"] = readings[j] if k > j else readings[i] if k < i else (readings[i] + readings[j]) / 2
        for name, prediction in predictions.items():
            block[name] = metrics(prediction, target)
            pooled.setdefault(name, ([], []))
            pooled[name][0].append(prediction)
            pooled[name][1].append(target)
        result["folds"][fold] = block
    for name, (p, t) in pooled.items():
        result["pooled"][name] = metrics(np.array(p), np.array(t))
    bs = {s: hard[(0, 1, s)] for s in SEEDS}
    main_runs = [r for r in json.loads((OUT / "results/rev/r1_runs.json").read_text())["runs"]
                 if r["variant"] == "hard" and r["shift_hours"] == 0]
    invariance = 0.0
    for r in main_runs:
        b, u, _ = bs[r["seed"]]
        invariance = max(invariance, float(np.max(np.abs(np.array(r["b_mm"]) - b))),
                         float(np.max(np.abs(np.array(r["K_mm_per_active_hour"]) * r["training_forcing_integral_hours"] - u))))
    result["hard_pinn_forcing_invariance_max_mm"] = invariance
    prefix_ratio = 226.0 / 65.0
    fit0 = [bs[s] for s in SEEDS]
    prefix_prediction = np.mean([b + u * (1 + prefix_ratio) for b, u, _ in fit0], axis=0)
    result["prefix_only_forecast"] = {"ratio": prefix_ratio,
                                      "hard_pinn": metrics(prefix_prediction, readings[2]),
                                      "exact": metrics(exact_fit(np.stack(readings[:2])).predict(prefix_ratio), readings[2])}
    (OUT / "rotation_v5.json").write_text(json.dumps(result, indent=1))
    print("ROTATION_V5_PASS", round(result["folds"]["forecast"]["hard_pinn_three_level"]["rmse"], 4),
          "invariance", invariance, flush=True)


if __name__ == "__main__":
    main()
