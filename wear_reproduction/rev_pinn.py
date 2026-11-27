"""Hard and soft integral PINNs with separate fitting and scoring."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import OUT, PACKAGE, exact_fit, observations, save_json
from .pinn_core import Forcing, gauss, tensor

torch.set_num_threads(1)
SEEDS = (11, 23, 37, 51, 71)
FORCINGS = ("operating", "pressure", "two_level", "three_level")


@dataclass(frozen=True, slots=True)
class Problem:
    prefix: np.ndarray
    forcing: Forcing
    hours: float
    a1: float
    hard_total_exposure: float | None = None


def total_exposure_ratio(problem: Problem) -> float:
    exposure = problem.hard_total_exposure
    if exposure is None:
        raise ValueError("Evaluation requires a known total exposure")
    return exposure / problem.a1


def problem_for(name: str, shift: float = 0.) -> Problem:
    """Interval totals suffice for the hard fit; no timeline is reconstructed."""
    assert shift == 0., "Boundary shifts require confidential buffered bucket inputs"
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    E = np.array(data["main_pressure_classifier"]["event_window_hours"]["24"])
    operating = np.diff(data["operating_hours_cumulative"])
    weights = {"pressure": [1., 1., 1.], "two_level": [10 / 7, 10 / 7, 1.],
               "three_level": [15 / 7, 10 / 7, 1.]}
    exposure = operating if name == "operating" else E @ np.array(weights[name])
    reduction = data["hard_fit_floating_point_reductions"][name]
    hours = reduction["training_hours"]
    forcing = Forcing(np.array([0., 1., float(operating.sum() / hours)]),
                      exposure / operating)
    return Problem(observations()[:2], forcing, hours, reduction["training_exposure"],
                   reduction["total_exposure"])


def confidential_problem(path, name: str) -> Problem:
    """Optional neutral NPZ timeline, supplied by an authorized data custodian."""
    data = np.load(path, allow_pickle=False)
    dt, day = data["dt_hours"], data["day"]
    train = (day >= 0) & (day < 65)
    primary = (day >= 0) & (day < 291)
    weights = {"operating": [1., 1., 1.], "pressure": [1., 1., 1.],
               "two_level": [10 / 7, 10 / 7, 1.], "three_level": [15 / 7, 10 / 7, 1.]}
    values = np.ones(primary.sum()) if name == "operating" else (
        data["pressure_ratio"][primary] * np.array(weights[name])[data["regime"][primary]])
    hours = float(dt[train].sum())
    duration = dt[primary]
    positive = duration > 0
    forcing = Forcing(np.r_[0., np.cumsum(duration[positive] / hours)], values[positive])
    a1 = float(forcing.integral(np.array([1.]))[0]) * hours
    return Problem(observations()[:2], forcing, hours, a1)


class RollerNet(nn.Module):
    """Separate roller networks, with trainable weights and positive outputs."""
    def __init__(self, inputs: int) -> None:
        super().__init__()
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, 32),
                          nn.Tanh(), nn.Linear(32, 1)) for _ in range(3)])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.stack([F.softplus(net(values)[..., 0]) for net in self.nets], dim=-2)


class Model(nn.Module):
    """Positive dimensionless coefficient, initial depth, and integral rate."""
    def __init__(self, b: np.ndarray, scale: float, time_ratio: float) -> None:
        super().__init__()
        self.coefficient = RollerNet(1)
        self.rate = RollerNet(2)
        self.anchor = nn.Parameter(torch.log(torch.expm1(tensor(b / scale))))
        self.register_buffer("x", torch.linspace(0., 1., 10))
        self.scale = scale
        self.time_ratio = time_ratio

    def b(self) -> torch.Tensor:
        return F.softplus(self.anchor)

    def k(self) -> torch.Tensor:
        return self.coefficient(self.x[:, None])

    def velocity(self, t: torch.Tensor) -> torch.Tensor:
        x = self.x.expand(t.numel(), 10)
        z = (t * self.time_ratio)[:, None].expand(t.numel(), 10)
        return self.rate(torch.stack((x, z), dim=-1))

    def increment(self, end: float, nodes: int) -> torch.Tensor:
        points, weights = gauss(nodes)
        t = tensor((points + 1) * end / 2)
        return (self.velocity(t) * tensor(weights * end / 2)[:, None, None]).sum(0) * self.time_ratio


def residual(model: Model, quadrature: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Dimensionless residual; exact forcing first/second moments at all jumps."""
    t, weights, mean, square = quadrature
    rate, k = model.velocity(t), model.k()
    return ((rate**2 - 2 * rate * k * mean[:, None, None]
             + k**2 * square[:, None, None]) * weights[:, None, None]).sum(0).mean()


def train(problem: Problem, seed: int, hard: bool, weight: float,
          updates: int, warm_updates: int = 1500) -> tuple[Model, dict]:
    """Warm-start from raw constrained LS; all stopping rules ignore target labels."""
    started = time.perf_counter()
    torch.manual_seed(seed)
    anchor = exact_fit(problem.prefix)
    scale = float(np.sqrt(np.mean((problem.prefix[1] - problem.prefix[0])**2)))
    model = Model(anchor.b, scale, problem.hours / problem.a1)
    desired_k = tensor(anchor.d / scale)
    optimizer = torch.optim.Adam(model.coefficient.parameters(), lr=.01)
    for _ in range(warm_updates):
        optimizer.zero_grad()
        loss = ((model.k() - desired_k)**2).mean()
        loss.backward()
        optimizer.step()
    # Warm-start N from the anchor rate ONLY on the first interval.
    prefix_forcing = Forcing(
        np.r_[problem.forcing.edges[problem.forcing.edges < 1], 1.],
        problem.forcing.values[:np.searchsorted(problem.forcing.edges, 1.)])
    prefix_q = prefix_forcing.moments(128)
    if not hard:
        optimizer = torch.optim.Adam(model.rate.parameters(), lr=.005)
        for _ in range(warm_updates):
            optimizer.zero_grad()
            t, w, mean, square = prefix_q
            v = model.velocity(t)
            loss = ((v**2 - 2 * v * desired_k * mean[:, None, None]
                     + desired_k**2 * square[:, None, None]) * w[:, None, None]).sum(0).mean()
            loss.backward()
            optimizer.step()
    params = list(model.coefficient.parameters()) + [model.anchor]
    if not hard:
        params += list(model.rate.parameters())
    optimizer = torch.optim.Adam(params, lr=.003)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9998)
    target = tensor(problem.prefix / scale)
    quadrature = problem.forcing.moments(128)
    trace = []
    for step in range(updates):
        optimizer.zero_grad()
        k = model.k()
        increment = k if hard else model.increment(1., 64)
        fitted = torch.stack((model.b(), model.b() + increment))
        observation = ((fitted - target)**2).mean()
        spatial = torch.diff(k, n=2, dim=1).square().mean()
        physics = torch.zeros(()) if hard else residual(model, quadrature)
        objective = observation + weight * physics + .01 * spatial
        objective.backward()
        optimizer.step()
        scheduler.step()
        if step % 250 == 0 or step == updates - 1:
            trace.append({"step": step + 1, "objective": float(objective.detach()),
                          "observation_mse_mm2": float(observation.detach()) * scale**2,
                          "residual_mse_scaled": float(physics.detach()),
                          "learning_rate": scheduler.get_last_lr()[0]})
    with torch.no_grad():
        b = model.b().numpy() * scale
        k = model.k().numpy() * scale / problem.a1
        total = float(problem.forcing.integral(np.array([problem.forcing.horizon]))[0]) * problem.hours
        if hard and problem.hard_total_exposure is not None:
            total = problem.hard_total_exposure
        exact = b + k * total
        predictions = [exact if hard else b + model.increment(problem.forcing.horizon, n).numpy() * scale
                       for n in (128, 256, 512)]
        first_increment = k * problem.a1 if hard else model.increment(1., 512).numpy() * scale
        fitted = np.stack((b, b + first_increment))
        mse = float(np.mean((fitted - problem.prefix)**2))
        second_increment = float(np.mean(predictions[-1] - fitted[1]))
        # Off-midpoint independent quadrature on every recorded positive-duration segment.
        res = 0.
        if not hard:
            widths = np.diff(problem.forcing.edges)
            for start in range(0, len(widths), 1024):
                sl = slice(start, start + 1024)
                for fraction in (.25, .75):
                    t = problem.forcing.edges[:-1][sl] + fraction * widths[sl]
                    error = model.velocity(tensor(t)).numpy() - (
                        model.k().numpy() * problem.forcing.values[sl, None, None])
                    res += float(np.sum(widths[sl] * np.mean(error**2, axis=(1, 2)))) / 2
            res /= problem.forcing.horizon
        collapse_pass = True
        if not hard:
            try:
                assert second_increment > 1., "mean second-interval increment <= 1 mm"
                assert mse < .5, "training MSE >= 0.5 mm2"
            except AssertionError:
                collapse_pass = False
        result = {"seed": seed, "variant": "hard" if hard else "soft",
                  "prediction_mm": predictions[-1].tolist(),
                  "same_coefficient_exact_prediction_mm": exact.tolist(),
                  "b_mm": b.tolist(), "K_mm_per_active_hour": k.tolist(),
                  "K_summary_mm_per_active_hour": {"mean": float(k.mean()), "min": float(k.min()), "max": float(k.max())},
                  "training_mse_mm2": mse, "residual_mse_scaled": res,
                  "residual_mse_mm2_per_hour2": res * (scale / problem.a1)**2,
                  "mean_second_increment_mm": second_increment,
                  "quadrature_128_256_max_difference_mm": float(np.max(np.abs(predictions[0] - predictions[1]))),
                  "quadrature_256_512_max_difference_mm": float(np.max(np.abs(predictions[1] - predictions[2]))),
                  "training_increment_64_512_max_difference_mm": 0. if hard else float(
                      np.max(np.abs(model.increment(1., 64).numpy() * scale - first_increment))),
                  "same_coefficient_exact_discrepancy_max_mm": float(np.max(np.abs(predictions[-1] - exact))),
                  "depth_scale_mm": scale, "time_scale_hours": problem.a1,
                  "training_hours": problem.hours, "training_forcing_integral_hours": problem.a1,
                  "residual_weight": weight, "updates": updates,
                  "collapse_check_pass": collapse_pass, "trace": trace,
                  "fit_seconds": time.perf_counter() - started, "status": "completed"}
    return model, result


def pilot_selection() -> dict:
    """Grid choice from manufactured pilot only; fixed tie-break, no field targets."""
    x = np.linspace(0., 1., 10)
    forcing = Forcing(np.array([0., .3, 1., 1.4, 2.]), np.array([1., 1.5, .8, 2.]))
    a1 = float(forcing.integral(np.array([1.]))[0])
    k = np.array([.5, 1., 1.5])[:, None] * (1 + .2 * x)
    b = np.full((3, 10), 5.)
    problem = Problem(np.stack((b, b + k * a1)), forcing, 1., a1)
    runs = []
    for weight in (.1, 1., 10.):
        _, run = train(problem, 11, False, weight, 2000, 500)
        run["selection_score"] = run["training_mse_mm2"] / run["depth_scale_mm"]**2 + run["residual_mse_scaled"]
        runs.append(run)
    chosen = min(runs, key=lambda r: (r["selection_score"], r["residual_weight"]))
    result = {"runs": runs, "selected_weight": chosen["residual_weight"],
              "selection": "Minimize dimensionless prefix observation MSE plus independent residual MSE; ties choose smaller weight"}
    save_json("results/rev/pilot_selection.json", result)
    return result


def job(spec: tuple[str, int, bool, float, float]) -> dict:
    """Run one seed, retain unsuccessful primary attempt and rule-defined fallback."""
    name, seed, hard, weight, shift = spec
    assert hard, "Field soft fits require confidential_problem(), never interval-mean forcing"
    problem = problem_for(name, shift)
    updates = 5000 if hard else 20000
    model, result = train(problem, seed, hard, weight, updates)
    attempts = [result]
    if not result["collapse_check_pass"]:
        # Reinitialize from the same anchor and seed; a priori longer-budget fallback.
        model, result = train(problem, seed, hard, weight, 40000)
        attempts.append(result)
    result = {**result, "forcing": name, "shift_hours": shift,
              "attempts": [{k: v for k, v in a.items()} for a in attempts],
              "failed_primary_attempt": not attempts[0]["collapse_check_pass"]}
    stem = f"{name}_{result['variant']}_{seed}_shift{shift:g}"
    torch.save(model.state_dict(), OUT / f"results/rev/{stem}.pt")
    save_json(f"results/rev/{stem}.json", result)
    print(f"WORKING: R1 {stem} - completed mse={result['training_mse_mm2']:.6g} increment={result['mean_second_increment_mm']:.6g}", flush=True)
    return result


def main() -> None:
    """Repeat only the original four clocks and five hard-fit seeds."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results/rev").mkdir(parents=True, exist_ok=True)
    weight = json.loads((PACKAGE / "wear_reproduction/protocol_rev.json").read_text())["neural"]["selected_residual_weight"]
    specs = [(name, seed, True, weight, 0.) for name in FORCINGS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as executor:
        runs = list(executor.map(job, specs))
    save_json("results/rev/r1_runs.json", {"runs": runs, "torch_version": torch.__version__})


if __name__ == "__main__":
    main()
