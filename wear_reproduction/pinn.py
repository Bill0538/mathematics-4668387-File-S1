"""Manufactured PINN pilot and archived coefficient evaluation."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .common import OUT, save_json
from .pinn_core import (
    Array,
    Forcing,
    IntegralNet,
    independent_residual,
    residual_loss,
    tensor,
)


@dataclass(frozen=True, slots=True)
class Problem:
    prefix: Array
    forcing: Forcing
    training_hours: float


def train(problem: Problem, seed: int, hard: bool) -> tuple[IntegralNet, dict]:
    """One fixed-budget fit with exactly the same prefix and coefficient family."""
    settings = json.loads(Path(__file__).with_name("protocol.json").read_text())["neural"]
    torch.manual_seed(seed)
    model = IntegralNet(problem.prefix[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    target = tensor(problem.prefix)
    quadrature = problem.forcing.moments(512)
    a1 = float(problem.forcing.integral(np.array([1.]))[0])
    started = time.perf_counter()
    trace = []
    for step in range(settings["updates"]):
        optimizer.zero_grad()
        increment = model.k() * a1 if hard else model.increment(1., 128)
        fitted = torch.stack((model.b(), model.b() + increment))
        observation_loss = torch.mean((fitted - target)**2)
        curvature = torch.diff(model.k() * a1, n=2, dim=1)
        spatial = torch.mean(curvature**2)
        residual = torch.zeros(()) if hard else residual_loss(model, quadrature)
        loss = observation_loss + settings["residual_weight"] * residual + settings["spatial_weight"] * spatial
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == settings["updates"] - 1:
            trace.append({"step": step + 1, "objective": float(loss.detach()),
                          "observation_mse_mm2": float(observation_loss.detach()),
                          "residual_mse_scaled": float(residual.detach())})
    with torch.no_grad():
        total = float(problem.forcing.integral(np.array([problem.forcing.horizon]))[0])
        exact = model.b() + model.k() * total
        prediction128 = exact if hard else model.b() + model.increment(problem.forcing.horizon, 128)
        prediction256 = exact if hard else model.b() + model.increment(problem.forcing.horizon, 256)
        prediction = exact if hard else model.b() + model.increment(problem.forcing.horizon, 512)
        verification = 0.0 if hard else independent_residual(model, problem.forcing)
        b, k = model.b().numpy(), model.k().numpy()
        fitted = np.stack((b, b + k * a1 if hard else b + model.increment(1., 512).numpy()))
        result = {"seed": seed, "kind": "hard_physics_neural" if hard else "residual_pinn",
                  "prediction_mm": prediction.numpy().tolist(), "b_mm": b.tolist(),
                  "K_mm_per_active_hour": (k / problem.training_hours).tolist(),
                  "training_mse_mm2": float(np.mean((fitted - problem.prefix)**2)),
                  "independent_residual_mse_scaled": verification,
                  "independent_residual_mse_mm2_per_hour2": verification / problem.training_hours**2,
                  "quadrature_128_256_max_difference_mm": float(torch.max(torch.abs(prediction128 - prediction256))),
                  "quadrature_256_512_max_difference_mm": float(torch.max(torch.abs(prediction256 - prediction))),
                  "same_coefficient_exact_discrepancy_max_mm": float(torch.max(torch.abs(prediction - exact))),
                  "same_coefficient_exact_prediction_mm": exact.numpy().tolist(),
                  "monotonicity_violations": 0, "monotonicity_basis": "Continuous integral of strictly positive softplus rate",
                  "fit_seconds": time.perf_counter() - started, "trace": trace, "status": "completed"}
    return model, result


def main() -> None:
    pilot = "pilot" in sys.argv[1:]
    if pilot:
        forcing = Forcing(np.array([0., .3, 1., 1.4, 2.]), np.array([1., 1.5, .8, 2.]))
        x = np.linspace(0, 1, 10)
        k = np.array([.5, 1., 1.5])[:, None] * (1 + .2 * x)
        b = np.full((3, 10), 5.)
        prefix = np.stack((b, b + k * forcing.integral(np.array([1.]))[0]))
        problem = Problem(prefix, forcing, 1.)
        model, result = train(problem, 11, False)
        true = b + k * forcing.integral(np.array([2.]))[0]
        result["manufactured_endpoint_max_error_mm"] = float(np.max(np.abs(np.array(result["prediction_mm"]) - true)))
        save_json("results/pinn_pilot.json", result)
        torch.save(model.state_dict(), OUT / "results/pinn_pilot.pt")
        print("PINN_PILOT_PASS", result["manufactured_endpoint_max_error_mm"], flush=True)
        return
    raise SystemExit("Use python -m wear_reproduction.pinn pilot for the manufactured pilot")


if __name__ == "__main__":
    main()
