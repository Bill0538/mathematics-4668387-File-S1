"""Fixed-budget, prefix-only regularization sensitivity; private soft input is explicit."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .common import PACKAGE, exact_fit
from .pinn_core import Forcing, independent_residual, tensor
from .rev_pinn import (
    FORCINGS,
    SEEDS,
    Model,
    confidential_problem,
    problem_for,
    residual,
    total_exposure_ratio,
)

SPATIAL = (0., .001, .01, .1)
RESIDUAL = (.1, 1., 10.)
RESULTS = PACKAGE / "results/revision"


def environment():
    cpuinfo = Path("/proc/cpuinfo")
    model = platform.processor()
    if cpuinfo.is_file():
        model = next((line.partition(":")[2].strip()
                      for line in cpuinfo.read_text().splitlines()
                      if line.startswith("model name")), model)
    return {"python": platform.python_version(), "device": "cpu", "dtype": "float64",
            "cpu_model": model, "logical_cpus": os.cpu_count(),
            "torch_threads_per_fit": 1, "platform": platform.platform(),
            "versions": {n: version(n) for n in ("numpy", "scipy", "pydantic", "torch")}}


def alpha_for(weight):
    return weight * 60 / 24


def curvature(values):
    return torch.diff(values, n=2, dim=1).square().mean()


def write_outputs(stem, payload, rows):
    import csv
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{stem}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (RESULTS / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(problem, seed, hard=True, spatial_weight=.01, residual_weight=1.,
        updates=None, warm_updates=1500):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    started = time.perf_counter()
    updates = (5000 if hard else 20000) if updates is None else updates
    torch.manual_seed(seed)
    anchor = exact_fit(problem.prefix)
    scale = float(np.sqrt(np.mean(np.diff(problem.prefix, axis=0)**2)))
    model = Model(anchor.b, scale, problem.hours / problem.a1)
    desired = tensor(anchor.d / scale)
    optimizer = torch.optim.Adam(model.coefficient.parameters(), lr=.01)
    for _ in range(warm_updates):
        optimizer.zero_grad()
        ((model.k() - desired)**2).mean().backward()
        optimizer.step()
    if not hard:
        edges = np.r_[problem.forcing.edges[problem.forcing.edges < 1.], 1.]
        prefix = Forcing(edges, problem.forcing.values[:len(edges)-1])
        t, weights, mean, square = prefix.moments(128)
        optimizer = torch.optim.Adam(model.rate.parameters(), lr=.005)
        for _ in range(warm_updates):
            optimizer.zero_grad()
            v = model.velocity(t)
            loss = ((v*v - 2*v*desired*mean[:, None, None]
                     + desired**2*square[:, None, None])*weights[:, None, None]).sum(0).mean()
            loss.backward()
            optimizer.step()
    params = list(model.coefficient.parameters()) + [model.anchor]
    if not hard:
        params += list(model.rate.parameters())
    optimizer = torch.optim.Adam(params, lr=.003)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9998)
    target = tensor(problem.prefix / scale)
    quadrature = problem.forcing.moments(128)
    for _ in range(updates):
        optimizer.zero_grad()
        k = model.k()
        increment = k if hard else model.increment(1., 64)
        obs = ((torch.stack((model.b(), model.b()+increment))-target)**2).mean()
        spatial = curvature(k)
        physics = torch.zeros(()) if hard else residual(model, quadrature)
        loss = obs + spatial_weight*spatial + residual_weight*physics
        loss.backward()
        optimizer.step()
        scheduler.step()
    fit_seconds = time.perf_counter()-started
    with torch.no_grad():
        k = model.k()
        increment = k if hard else model.increment(1., 64)
        obs = ((torch.stack((model.b(), model.b()+increment))-target)**2).mean().item()
        spatial = curvature(k).item()
        physics = 0. if hard else residual(model, quadrature).item()
        independent = 0. if hard else independent_residual(model, problem.forcing)
        b = model.b().numpy()*scale
        d = k.numpy()*scale
        total = problem.hard_total_exposure
        if total is None:
            total = problem.forcing.integral(np.array([problem.forcing.horizon]))[0]*problem.hours
        prediction = b+d*(total/problem.a1) if hard else (
            b+model.increment(problem.forcing.horizon, 512).numpy()*scale)
        endpoint = b+increment.numpy()*scale
        second_increment = float(np.mean(prediction-endpoint))
        run = {"seed": seed, "variant": "hard" if hard else "soft", "status": "completed",
               "spatial_weight": spatial_weight, "matched_regression_alpha": alpha_for(spatial_weight),
               "residual_weight": residual_weight, "observation_scaled": obs,
               "training_mse_mm2": obs*scale**2, "spatial_raw": spatial,
               "spatial_weighted": spatial_weight*spatial, "residual_scaled": physics,
               "residual_weighted": residual_weight*physics, "independent_residual_scaled": independent,
               "objective": obs+spatial_weight*spatial+residual_weight*physics,
               "b_mm": b.tolist(), "d_mm": d.tolist(), "prediction_mm": prediction.tolist(),
               "depth_scale_mm": scale, "fit_seconds": fit_seconds,
               "updates": updates, "coefficient_warm_updates": warm_updates,
               "rate_warm_updates": 0 if hard else warm_updates,
               "mean_second_increment_mm": second_increment,
               "collapse_check_pass": hard or (obs*scale**2 < .5 and second_increment > 1.),
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "active_parameter_count": sum(p.numel() for p in params)}
    return model, run


def settings():
    return [(s, 1.) for s in SPATIAL] + [(.01, r) for r in RESIDUAL if r != 1.]


def result_path(spec):
    name, seed, hard, s, r, _ = spec
    return RESULTS / f"pinn_sensitivity_{name}_{'hard' if hard else 'soft'}_{seed}_s{s:g}_r{r:g}.json"


def resume_runs(specs):
    runs, pending = [], []
    for spec in specs:
        path = result_path(spec)
        if not path.exists():
            pending.append(spec)
            continue
        run = json.loads(path.read_text())
        name, seed, hard, s, r, _ = spec
        expected = {"forcing": name, "seed": seed, "variant": "hard" if hard else "soft",
                    "spatial_weight": s, "residual_weight": r, "status": "completed",
                    "updates": 5000 if hard else 20000, "coefficient_warm_updates": 1500,
                    "rate_warm_updates": 0 if hard else 1500}
        if any(run.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Checkpoint contract mismatch: {path.name}")
        for key in ("b_mm", "d_mm", "prediction_mm"):
            values = np.asarray(run[key])
            if values.shape != (3, 10) or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid checkpoint {key}: {path.name}")
        runs.append(run)
    return runs, pending


def job(spec):
    name, seed, hard, s, r, private_path = spec
    problem = problem_for(name) if hard else confidential_problem(private_path, name)
    _model, run = fit(problem, seed, hard, s, r)
    run["forcing"] = name
    run["sweep"] = "spatial" if r == 1. else "residual"
    if hard:
        b, d = np.array(run["b_mm"]), np.array(run["d_mm"])
        run["predictions_by_forcing_mm"] = {
            c: (b+d*total_exposure_ratio(problem_for(c))).tolist()
            for c in FORCINGS}
        matched = exact_fit(problem.prefix, alpha_for(s))
        run["matched_regression_b_max_difference_mm"] = float(np.max(np.abs(b-matched.b)))
        run["matched_regression_d_max_difference_mm"] = float(np.max(np.abs(d-matched.d)))
    path = result_path(spec)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, allow_nan=False))
    print(f"FIT_DONE {path.stem} {run['fit_seconds']:.1f}s", flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-forcing", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="Reuse validated full-budget per-fit records")
    args = parser.parse_args()
    specs = [("operating", seed, True, s, 1., None) for seed in SEEDS for s in SPATIAL]
    if args.private_forcing:
        specs += [(c, seed, False, s, r, str(args.private_forcing))
                  for c in FORCINGS for seed in SEEDS for s, r in settings()]
    runs, pending = resume_runs(specs) if args.resume else ([], specs)
    reused = len(runs)
    print(f"PINN_SENSITIVITY_START reused={reused} pending={len(pending)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, spec): spec for spec in pending}
        for future in as_completed(futures):
            spec = futures[future]
            try:
                runs.append(future.result())
            except (RuntimeError, ValueError, FloatingPointError, OverflowError) as error:
                runs.append({"forcing": spec[0], "seed": spec[1], "variant": "hard" if spec[2] else "soft",
                             "spatial_weight": spec[3], "residual_weight": spec[4],
                             "status": "failed", "error": repr(error)})
    scalar = ("forcing", "seed", "variant", "spatial_weight", "residual_weight", "status",
              "training_mse_mm2", "observation_scaled", "spatial_raw", "spatial_weighted",
              "residual_scaled", "residual_weighted", "independent_residual_scaled", "objective",
              "fit_seconds", "collapse_check_pass")
    rows = [{k: run.get(k) for k in scalar} for run in runs]
    write_outputs("pinn_sensitivity", {"environment": environment(), "runs": runs,
                  "private_input_used": bool(args.private_forcing), "timeline_included": False,
                  "resume_reused_runs": reused, "resume_submitted_runs": len(pending),
                  "selection": "Fixed separate sweeps; no Inspection 3 labels accessed",
                  "hard_fit_reuse": "Normalized hard fit invariant to forcing; predict four released clocks",
                  "soft_scope": "Conditional reconstruction with both intervals' forcing, no future wear labels"},
                  rows)
    print(f"PINN_SENSITIVITY_DONE runs={len(runs)} failures={sum(r['status']=='failed' for r in runs)}", flush=True)
    if any(r["status"] == "failed" for r in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
