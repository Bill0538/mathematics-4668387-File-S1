"""Exact solution, window priority, degenerate cases, and inverse conditioning."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.integrate import solve_ivp

from .common import exact_fit, save_json, sha256


def main() -> None:
    from . import event_config as config
    from . import event_weighting as weighting
    events = (weighting.EventExposure(.5, 2., .5, 1.),
              weighting.EventExposure(1., 3., 1., 1.))
    model = weighting.EventWearModel(config.EventWeightConfig(), events)
    points = np.array([0., .5, 1., 2., 3., 4.])
    multiplier = np.array([model.multiplier(float(t)) for t in points[:-1]])
    integral = model.integrated_multiplier(0., 4.)
    assert abs(integral - np.diff(points) @ multiplier) < 1e-12
    assert model.multiplier(1.5) <= model.policy.max_multiplier
    records = []
    for name, duty, K in (("irregular_operation", np.array([1., .3, 0., .8, 1.]), .7),
                         ("no_operation", np.zeros(5), .7),
                         ("zero_rate", np.ones(5), 0.),
                         ("missing_observed_only", np.array([1., 0., 0., 1., .4]), .7)):
        forcing = multiplier * duty * np.array([.8, 1., 1.2, .9, 1.1])
        current = 2.
        exact = 2. + K * np.r_[0., np.cumsum(np.diff(points) * forcing)]
        numeric = [current]
        for i, (left, right) in enumerate(itertools.pairwise(points)):
            solution = solve_ivp(lambda t, h, K=K, forcing=forcing, i=i: np.full_like(h, K * forcing[i]),
                                 (left, right), [current], rtol=1e-11, atol=1e-12)
            assert solution.success
            current = float(solution.y[0, -1])
            numeric.append(current)
        error = float(np.max(np.abs(np.array(numeric) - exact)))
        assert error < 1e-10 and np.all(np.diff(exact) >= 0)
        records.append({"case": name, "maximum_ode_error_mm": error, "exact_end_mm": float(exact[-1]),
                        "monotonicity_pass": True, "points": points.tolist(), "exact": exact.tolist()})
    perturbations = []
    for dA in (-.9, -.5, -.1, .1, .5):
        A, K, dd = 1., .4, .02
        estimate = (K * A + dd) / (A + dA)
        error = abs(estimate - K)
        bound = (abs(dd) + K * abs(dA)) / (A - abs(dA))
        assert error <= bound + 1e-12
        perturbations.append({"delta_A": dA, "coefficient_error": error, "equation10_bound": bound})
    conditioning = []
    for eps in (1., .1, .01, .001, .0001):
        E = np.array([[1., 0., 0.], [0., 1., 0.], [1., 1., eps]])
        product = E @ np.array([2., 1.5, 1.])
        changed = product + np.array([0., 0., .00001])
        estimate = np.linalg.solve(E, changed)
        error = float(np.linalg.norm(estimate - np.array([2., 1.5, 1.])))
        sigma = float(np.linalg.svd(E, compute_uv=False)[-1])
        assert error <= .00001 / sigma + 1e-12
        conditioning.append({"epsilon": eps, "sigma_min": sigma, "product_coefficient_error": error,
                             "inverse_singular_bound": .00001 / sigma})
    noisy = np.stack((np.full((3, 10), 2.), np.full((3, 10), 1.)))
    fit = exact_fit(noisy)
    assert np.array_equal(fit.d, np.zeros((3, 10))) and np.array_equal(fit.b, np.full((3, 10), 1.5))
    save_json("results/forward_checks.json", {
        "forward_cases": records, "event_window_integral": integral,
        "event_max_overlap_pass": True, "signed_observation_fit_pass": True,
        "inverse_perturbations": perturbations, "near_singular": conditioning,
        "reused_event_kernel_sha256": sha256(__import__("pathlib").Path(weighting.__file__)),
        "missingness_scope": "Observed-only zero contribution is a lower exposure scenario, never a shutdown classification"})
    print("FORWARD_CHECKS_PASS", max(r["maximum_ode_error_mm"] for r in records), flush=True)


if __name__ == "__main__":
    main()
