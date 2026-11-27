"""Warm-up plus five fixed-work repetitions; fitting and inference timed separately."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .common import exact_fit
from .pinn_sensitivity import environment, fit, write_outputs
from .rev_evaluate import shared_shape
from .rev_pinn import SEEDS, problem_for, total_exposure_ratio


def benchmark_seed(seed):
    torch.set_num_threads(1)
    problem = problem_for("three_level")
    prefix = problem.prefix
    ratio = total_exposure_ratio(problem)
    rows = []
    for method in ("exact", "curvature", "shared_shape", "hard_pinn"):
        for repetition in range(-1, 5):
            started = time.perf_counter_ns()
            if method == "hard_pinn":
                model, record = fit(problem, seed)
                fit_seconds = record["fit_seconds"]
                parameters = record["parameter_count"]
                active = record["active_parameter_count"]
                budget = "1500 coefficient warm + 5000 joint Adam updates"
                start_inference = time.perf_counter_ns()
                with torch.no_grad():
                    prediction = (model.b()+model.k()*ratio).numpy()*model.scale
                inference_seconds = (time.perf_counter_ns()-start_inference)*1e-9
                b, d = np.array(record["b_mm"]), np.array(record["d_mm"])
            else:
                estimator = shared_shape(prefix) if method == "shared_shape" else (
                    exact_fit(prefix, .025 if method == "curvature" else 0.))
                fit_seconds = (time.perf_counter_ns()-started)*1e-9
                parameters = 43 if method == "shared_shape" else 60
                active = 42 if method == "shared_shape" else 60
                budget = ("bounded least_squares max_nfev=5000" if method == "shared_shape" else
                          "3 bounded linear solves max_iter=1000" if method == "curvature" else
                          "closed form joint nonnegative projection")
                start_inference = time.perf_counter_ns()
                with torch.no_grad():
                    prediction = estimator.b+estimator.d*ratio
                inference_seconds = (time.perf_counter_ns()-start_inference)*1e-9
                b, d = estimator.b, estimator.d
            if repetition >= 0:
                obs = float(np.mean((np.stack((b, b+d))-prefix)**2))
                rows.append({"method": method, "seed": seed, "repetition": repetition+1,
                             "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
                             "parameter_count": parameters, "active_parameter_count": active,
                             "nuisance_anchor_parameters": 30, "optimizer_budget": budget,
                             "training_mse_mm2": obs, "prediction_mean_mm": float(prediction.mean())})
        print(f"BENCH_METHOD_DONE seed={seed} method={method}", flush=True)
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(benchmark_seed, SEEDS) for row in batch]
    summary = {}
    for method in ("exact", "curvature", "shared_shape", "hard_pinn"):
        runs = [r for r in rows if r["method"] == method]
        summary[method] = {key: {"median": float(np.median([r[key] for r in runs])),
                                 "min": min(r[key] for r in runs), "max": max(r[key] for r in runs)}
                           for key in ("fit_seconds", "inference_seconds")}
    write_outputs("pinn_benchmark", {"environment": environment(), "runs": rows, "summary": summary,
                  "work": "One 60-reading fit and one 30-location final-exposure prediction",
                  "warmup": "One complete fit and inference per method per seed, then five repetitions",
                  "timing_boundary": "Imports and input loading excluded; hard fit includes seed setup, exact-fit initialization, model construction, warm starts and joint optimization; post-fit diagnostics and serialization excluded",
                  "thread_control": "torch=1; invoke with OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1",
                  "parameter_count_note": "Hard model retains inactive rate networks; shared shape 43 raw parameters with one scale gauge gives 42 active coordinates. Counts are not statistical degrees of freedom.",
                  "regularization": "curvature alpha=.025; hard lambda_s=.01; exact/shared shape unpenalized",
                  "inference_note": "Hard inference evaluates neural coefficient and anchor, then exact integration; analytical methods use fitted arrays"},
                  rows)
    print("PINN_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()
