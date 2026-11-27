"""N5: original random stream, paired depth/ratio fits, and explicit MC failures."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from .common import PACKAGE, observations
from .depth_estimation import direct_depth, in_domain, pooled_ratio

SEED = 20261014
ADOPTED = np.array([15 / 7, 10 / 7, 1.])
NOMINAL = np.array([.14900473, .85099527, 0.])
OUTPUT = PACKAGE / "results/revision"


def inputs():
    rows = np.array(json.loads((PACKAGE / "design/v23_inspection_inputs.json").read_text())["exposure_rows"])
    published = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    if not np.array_equal(rows, published["main_pressure_classifier"]["event_window_hours"]["24"]):
        raise ValueError("published exposure inputs disagree")
    y = observations()
    increment = y[1] - y[0]
    main = np.zeros((3, 10), bool)
    main[:, 3:6] = True
    return rows, y[0], increment, {"main": main, "positive": increment > 0}


def clean_depths(rows, weights, base, increment):
    if np.any(increment <= 0) or np.any(np.asarray(weights) <= 0):
        raise ValueError("manufactured coefficients and true weights must be positive")
    rates = increment / (rows[0] @ ADOPTED)
    return np.column_stack([base, base[:, None] + np.cumsum(np.outer(rates, rows @ weights), axis=1)])


def compare(depths, rows):
    return {f"{name}_{domain}": estimator(depths, rows, ordered=domain == "ordered")
            for name, estimator in (("ratio", pooled_ratio), ("depth", direct_depth))
            for domain in ("unconstrained", "ordered")}


def summarize(fit, truth, constrained):
    weights, failed = fit["weights"], fit["failed"]
    n, valid = len(weights), ~failed
    error = weights[valid] - np.asarray(truth)[:2]
    joint = np.full(n, np.inf)
    joint[valid] = np.linalg.norm(error, axis=1)
    success = joint <= .25
    result = {"replicates": n, "finite_estimates": int(valid.sum()),
              "failure_count": int(failed.sum()), "failure_rate": float(failed.mean()),
              "failure_reason": fit["reason"] if failed.any() else None,
              "success_le_0_25": float(success.mean()),
              "success_mcse": float(np.sqrt(success.mean() * (1 - success.mean()) / n)),
              "domain_violation_rate": None if constrained else float((valid & ~in_domain(weights)).sum() / n),
              "boundary_hit_rate": float(fit["boundary"].sum() / n) if constrained else None}
    for p, label in ((.5, "joint_median"), (.9, "joint_p90")):
        value = np.sort(joint)[min(n - 1, int(np.ceil(p * n)) - 1)]
        result[label] = float(value) if np.isfinite(value) else None
        result[label + "_is_infinite"] = bool(not np.isfinite(value))
    for column, name in enumerate(("H", "M")):
        e = error[:, column]
        result["bias_" + name] = float(e.mean()) if len(e) else None
        result["rmse_" + name] = float(np.sqrt(np.mean(e ** 2))) if len(e) else None
        result["bias_mcse_" + name] = float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else None
        sq = e ** 2
        rmse = result["rmse_" + name]
        result["rmse_mcse_" + name] = float(sq.std(ddof=1) / (2 * rmse * np.sqrt(len(e)))) if len(e) > 1 and rmse else None
    result["negative_rate_fit_rate"] = float(fit["negative_rate"].mean()) if "negative_rate" in fit else None
    return result


def paired_summary(fits, truth):
    answer = {}
    for domain in ("unconstrained", "ordered"):
        ratio, depth = fits["ratio_" + domain], fits["depth_" + domain]
        er = np.linalg.norm(ratio["weights"] - truth[:2], axis=1)
        ed = np.linalg.norm(depth["weights"] - truth[:2], axis=1)
        sr, sd = (~ratio["failed"]) & (er <= .25), (~depth["failed"]) & (ed <= .25)
        delta = sd.astype(float) - sr
        answer[domain] = {"depth_minus_ratio_success": float(delta.mean()),
                          "paired_mcse": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None}
    return answer


def retain(path, fits):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: fit["weights"] for name, fit in fits.items()},
                        **{name + "_failed": fit["failed"] for name, fit in fits.items()})


def metadata(replicates):
    files = ["data/table_A1_readings.csv", "data/exposure_rows.json", "design/v23_inspection_inputs.json",
             "wear_reproduction/depth_estimation.py", "wear_reproduction/weight_recovery.py",
             "wear_reproduction/design_recovery.py"]
    return {"seed": SEED, "planned_replicates": replicates,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "input_and_code_sha256": {p: hashlib.sha256((PACKAGE / p).read_bytes()).hexdigest() for p in files},
            "weights": {"reference": "w_L=1", "unconstrained": "R^2", "ordered": "1<=w_M<=w_H<=3"},
            "nuisance": "unrestricted station intercepts and rates; identical weight domains for both estimators",
            "summary": "bias/RMSE conditional on finite estimates, explicitly counted; failures count as unsuccessful and infinite joint errors; rate denominators include all replicates",
            "mc_error": "binomial success SE; sample mean SE; delta-method RMSE SE; quantile intervals use binomial order-statistic ranks",
            "data_scope": "synthetic ideal corrected depths with stable K; historical net depths are not treated as corrected wear; no field metrology asserted"}


def quantile_intervals(fit, truth):
    joint = np.linalg.norm(fit["weights"] - truth[:2], axis=1)
    joint[fit["failed"]] = np.inf
    ordered, n = np.sort(joint), len(joint)
    intervals = {}
    for p, label in ((.5, "joint_median_mc95"), (.9, "joint_p90_mc95")):
        width = 1.96 * np.sqrt(n * p * (1 - p))
        ranks = [max(0, int(np.floor(n * p - width)) - 1),
                 min(n - 1, int(np.ceil(n * p + width)))]
        intervals[label] = [float(ordered[k]) if np.isfinite(ordered[k]) else None for k in ranks]
    return intervals


def run(replicates=20000, output=OUTPUT):
    if replicates < 1:
        raise ValueError("replicates must be positive")
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    e, base, increment, zones = inputs()
    rng = np.random.default_rng(SEED)
    results, original = [], []
    for zone, mask in zones.items():
        for hours in (1000., 3000., 10000.):
            rows = np.vstack([e, hours * NOMINAL])
            clean = clean_depths(rows, ADOPTED, base[mask], increment[mask])
            for epsilon in (0., .25, .5, 1.):
                n = replicates if epsilon else 1
                noisy = clean + rng.uniform(-epsilon, epsilon, (n, *clean.shape))
                fits = compare(noisy, rows)
                case = {"zone": zone, "hours": hours, "epsilon_mm": epsilon}
                archive = f"weight_samples/case_{len(results):03d}.npz"
                retain(output / archive, fits)
                result = {**case, "estimates": archive, "estimators": {
                    name: {**summarize(fit, ADOPTED, name.endswith("_ordered")),
                           **quantile_intervals(fit, ADOPTED)} for name, fit in fits.items()},
                    "paired_estimators": paired_summary(fits, ADOPTED)}
                results.append(result)
                w = fits["ratio_unconstrained"]["weights"]
                errors = np.linalg.norm(w - ADOPTED[:2], axis=1)
                original.append({**case, "median_weight_error": float(np.median(errors)),
                                 "p90_weight_error": float(np.quantile(errors, .9)),
                                 "share_within_0_25": float((errors <= .25).mean()),
                                 "share_in_ordered_box": float(in_domain(w, 0).mean())})
    payload = {**metadata(replicates), "rng_protocol": "legacy zone/hour/epsilon order, including one uniform zero-noise draw; estimators receive identical depths",
               "zero_noise_replicates": 1, "runtime_seconds": time.perf_counter() - started, "results": results}
    (output / "weight_recovery.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    (output / "weight_original_pooled_ratio.json").write_text(json.dumps({"seed": SEED, "replicates": replicates, "results": original}, indent=2) + "\n")
    print(f"WEIGHT_COMPLETE cases={len(results)} replicates={replicates} seconds={payload['runtime_seconds']:.3f}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.replicates, args.output)
