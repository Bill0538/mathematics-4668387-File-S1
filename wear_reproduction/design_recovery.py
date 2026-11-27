"""N6: fixed-budget comparisons with common random depths across designs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .depth_estimation import VERTICES
from .weight_recovery import (
    ADOPTED,
    NOMINAL,
    OUTPUT,
    SEED,
    clean_depths,
    compare,
    inputs,
    metadata,
    paired_summary,
    quantile_intervals,
    retain,
    summarize,
)


def designs(e):
    historical = e / e.sum(axis=1)[:, None]
    return {"nominal": NOMINAL, "rounded": np.array([.15, .85, 0]),
            "robust": np.array([.13, .87, 0]), "pure_H": np.array([1., 0, 0]),
            "pure_M": np.array([0., 1, 0]), "pure_L": np.array([0., 0, 1]),
            "historical_1": historical[0], "historical_2": historical[1],
            "historical_half": historical.mean(axis=0)}


def noise_fields(replicates, seed=SEED):
    if replicates < 1:
        raise ValueError("replicates must be positive")
    rng = np.random.default_rng(seed)
    independent = rng.uniform(-1, 1, (replicates, 30, 4))
    inspection = rng.uniform(-1, 1, (replicates, 1, 4))
    roller = np.repeat(rng.uniform(-1, 1, (replicates, 3, 4)), 10, axis=1)
    return {"independent": independent,
            "inspection_shared": (independent + inspection) / np.sqrt(2),
            "roller_inspection_shared": (independent + roller) / np.sqrt(2)}


def geometry(rows, weights):
    rank = np.linalg.matrix_rank(rows)
    a = rows @ weights
    relation = rows[1:, :2] - (a[1:] / a[0])[:, None] * rows[0, :2]
    values = np.linalg.svd(relation, compute_uv=False)
    return {"exposure_rank": int(rank), "sigma_min": float(values[-1]) if rank == 3 else 0.,
            "relation_condition": float(values[0] / values[-1]) if rank == 3 else None,
            "identifiable": bool(rank == 3)}


def run(replicates=20000, output=OUTPUT):
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    e, base, increment, zones = inputs()
    fields = noise_fields(replicates)
    weights = {"adopted": ADOPTED, "interior_2_1.5": np.array([2., 1.5, 1.]),
               "interior_2.75_1.25": np.array([2.75, 1.25, 1.]),
               **{f"vertex_{i}": np.r_[v, 1.] for i, v in enumerate(VERTICES)}}
    results = []
    for weight_name, truth in weights.items():
        for zone, mask in zones.items():
            for scenario, field in fields.items():
                for epsilon in (0., .25, .5, 1.):
                    n = replicates if epsilon else 1
                    noise = epsilon * field[:n, mask.ravel()]
                    nominal_fits = None
                    for name, mix in designs(e).items():
                        rows = np.vstack([e, 1000 * mix])
                        clean = clean_depths(rows, truth, base[mask], increment[mask])
                        fits = compare(clean + noise, rows)
                        if name == "nominal":
                            nominal_fits = fits
                        archive = f"design_samples/case_{len(results):04d}.npz"
                        retain(output / archive, fits)
                        paired = {}
                        assert nominal_fits is not None
                        for estimator, fit in fits.items():
                            nominal = nominal_fits[estimator]
                            success = (~fit["failed"]) & (np.linalg.norm(fit["weights"] - truth[:2], axis=1) <= .25)
                            reference = (~nominal["failed"]) & (np.linalg.norm(nominal["weights"] - truth[:2], axis=1) <= .25)
                            delta = success.astype(float) - reference
                            paired[estimator] = {"success_minus_nominal": float(delta.mean()),
                                                 "paired_mcse": float(delta.std(ddof=1) / np.sqrt(n)) if n > 1 else None}
                        results.append({"weight_name": weight_name, "true_weights": truth.tolist(), "zone": zone,
                                        "noise": scenario, "epsilon_mm": epsilon, "marginal_rms_mm": epsilon / np.sqrt(3),
                                        "hours": 1000., "design": name, "shares": mix.tolist(), "estimates": archive,
                                        **geometry(rows, truth),
                                        "estimators": {k: {**summarize(v, truth, k.endswith("_ordered")),
                                                           **quantile_intervals(v, truth)} for k, v in fits.items()},
                                        "paired_estimators": paired_summary(fits, truth),
                                        "paired_to_nominal": paired})
        print(f"DESIGN_PROGRESS weights={weight_name} cases={len(results)}", flush=True)
    payload = {**metadata(replicates), "fixed_budget_pressure_normalized_hours": 1000.,
               "noise_protocol": "four depths perturbed before differencing; uniform(-epsilon,epsilon) independent base; shared scenarios combine independent and inspection or roller-inspection uniforms divided by sqrt(2), giving shared variance fraction 1/2 and matched marginal RMS epsilon/sqrt(3)",
               "rng_protocol": "new stream seed20261014; draw full (replicates,30,4), then (replicates,1,4), then (replicates,3,4); same fields for every design, weight, epsilon and station subset",
               "coefficient_protocol": "K fixed across designs and true-weight scenarios at positive first increment/(historical row1 @ adopted weights)",
               "zero_noise_replicates": 1, "runtime_seconds": time.perf_counter() - started, "results": results}
    (output / "design_recovery.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"DESIGN_COMPLETE cases={len(results)} replicates={replicates} seconds={payload['runtime_seconds']:.3f}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.replicates, args.output)
