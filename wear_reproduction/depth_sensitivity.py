"""Forward-prefix depth-dependence with explicit coefficient versus increment penalties."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from .common import exact_fit, observations
from .pinn_core import tensor
from .pinn_sensitivity import RESULTS, curvature, environment, fit, write_outputs
from .rev_pinn import FORCINGS, SEEDS, Model, problem_for, total_exposure_ratio

BETAS = (0., .005, .01, .02, .03, .05, .075, .1, .15, .2)
PENALTIES = ("coefficient", "none", "increment")


def grow(b, u, beta, exposure=1.):
    if beta == 0:
        return b+u*exposure
    exponent = beta*u*exposure
    change = torch.expm1(exponent) if isinstance(exponent, torch.Tensor) else np.expm1(exponent)
    return b+(1+beta*b)*change/beta


def exact_start(prefix, beta):
    anchor = exact_fit(prefix)
    if beta == 0:
        return anchor.b, anchor.d
    u = np.log1p(beta*anchor.d/(1+beta*anchor.b))/beta
    return anchor.b, u


def penalty_value(b, u, beta, mode):
    if mode == "none":
        return u.sum()*0
    return curvature(u if mode == "coefficient" or beta == 0 else grow(b, u, beta)-b)


def fit_depth(prefix, beta, seed, mode, updates=5000, warm_updates=1500):
    if beta == 0:
        template = problem_for("operating")
        from .rev_pinn import Problem
        problem = Problem(prefix, template.forcing, template.hours, template.a1,
                          template.hard_total_exposure)
        _, linear = fit(problem, seed, spatial_weight=0. if mode == "none" else .01,
                        updates=updates, warm_updates=warm_updates)
        bmm, umm = np.array(linear["b_mm"]), np.array(linear["d_mm"])
        return {"seed": seed, "beta_per_mm": beta, "penalty": mode, "status": "completed",
                "observation_scaled": linear["observation_scaled"],
                "observation_mm2": linear["training_mse_mm2"],
                "penalty_raw": 0. if mode == "none" else linear["spatial_raw"],
                "penalty_weighted": linear["spatial_weighted"], "objective": linear["objective"],
                "physical_residual": 0., "b_mm": bmm.tolist(), "u_mm": umm.tolist(),
                "first_increment_mm": umm.tolist(),
                "predictions_by_forcing_mm": {
                    c: (bmm+umm*total_exposure_ratio(problem_for(c))).tolist() for c in FORCINGS},
                "depth_scale_mm": linear["depth_scale_mm"], "updates": updates,
                "warm_updates": warm_updates, "fit_seconds": linear["fit_seconds"]}
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started = time.perf_counter()
    b0, u0 = exact_start(prefix, beta)
    scale = float(np.sqrt(np.mean(np.diff(prefix, axis=0)**2)))
    model = Model(b0, scale, 1.)
    target_u = tensor(u0/scale)
    optimizer = torch.optim.Adam(model.coefficient.parameters(), lr=.01)
    for _ in range(warm_updates):
        optimizer.zero_grad()
        ((model.k()-target_u)**2).mean().backward()
        optimizer.step()
    params = list(model.coefficient.parameters())+[model.anchor]
    optimizer = torch.optim.Adam(params, lr=.003)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9998)
    target = tensor(prefix/scale)
    for _ in range(updates):
        optimizer.zero_grad()
        b, u = model.b(), model.k()
        second = grow(b, u, beta*scale)
        observation = ((torch.stack((b, second))-target)**2).mean()
        penalty = penalty_value(b, u, beta*scale, mode)
        (observation+.01*penalty).backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        b, u = model.b(), model.k()
        second = grow(b, u, beta*scale)
        obs = ((torch.stack((b, second))-target)**2).mean().item()
        penalty = penalty_value(b, u, beta*scale, mode).item()
        bmm, umm = b.numpy()*scale, u.numpy()*scale
        prediction = {c: grow(bmm, umm, beta, total_exposure_ratio(problem_for(c))).tolist()
                      for c in FORCINGS}
        return {"seed": seed, "beta_per_mm": beta, "penalty": mode, "status": "completed",
                "observation_scaled": obs, "observation_mm2": obs*scale**2,
                "penalty_raw": penalty, "penalty_weighted": .01*penalty,
                "objective": obs+.01*penalty, "physical_residual": 0.,
                "b_mm": bmm.tolist(), "u_mm": umm.tolist(),
                "first_increment_mm": (second.numpy()-b.numpy()).__mul__(scale).tolist(),
                "predictions_by_forcing_mm": prediction, "depth_scale_mm": scale,
                "updates": updates, "warm_updates": warm_updates, "fit_seconds": time.perf_counter()-started}


def job(spec):
    beta, seed, mode = spec
    run = fit_depth(observations()[:2], beta, seed, mode)
    RESULTS.mkdir(parents=True, exist_ok=True)
    import json
    stem = f"depth_{mode}_beta{beta:g}_seed{seed}"
    (RESULTS/f"{stem}.json").write_text(json.dumps(run, allow_nan=False))
    print(f"DEPTH_FIT_DONE {stem} {run['fit_seconds']:.1f}s", flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    specs = [(beta, seed, mode) for beta in BETAS for seed in SEEDS for mode in PENALTIES]
    runs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, spec): spec for spec in specs}
        for future in as_completed(futures):
            beta, seed, mode = futures[future]
            try:
                runs.append(future.result())
            except (RuntimeError, ValueError, FloatingPointError, OverflowError) as error:
                runs.append({"beta_per_mm": beta, "seed": seed, "penalty": mode,
                             "status": "failed", "error": repr(error)})
    keys = ("beta_per_mm", "seed", "penalty", "status", "observation_scaled", "observation_mm2",
            "penalty_raw", "penalty_weighted", "physical_residual", "objective", "fit_seconds")
    write_outputs("depth_sensitivity", {"environment": environment(), "runs": runs,
                  "fitting_scope": "Inspections 1 and 2 only, all 30 stations; fixed beta scenarios",
                  "interpretation": "Objective decrease is parameterization dependent, not beta identification",
                  "normalization": "Mean over 60 observations; mean over 24 second differences; lambda_s=.01",
                  "legacy_reporter_correction": "Original depth_pinn.py reported observation_mm2/scale**2/2; optimizer used mean without extra /2"},
                  [{k: r.get(k) for k in keys} for r in runs])
    print(f"DEPTH_SENSITIVITY_DONE runs={len(runs)} failures={sum(r['status']=='failed' for r in runs)}", flush=True)
    if any(r["status"] == "failed" for r in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
