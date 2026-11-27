"""Deterministic Theorem 3 certificate from analytic network derivative bounds."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .common import OUT, save_json, save_rows
from .pinn_core import IntegralNet, tensor


def main() -> None:
    assert (OUT / "results/pinn_pilot.pt").exists()
    initial = np.full((3, 10), 5.)
    model = IntegralNet(initial)
    model.load_state_dict(torch.load(OUT / "results/pinn_pilot.pt", weights_only=True))
    edges = np.array([0., .3, 1., 1.4, 2.])
    fhat = np.array([1., 1.5, .8, 2.])
    true_k = np.array([.5, 1., 1.5])[:, None] * (1 + .2 * np.linspace(0, 1, 10))
    vmax, derivative = model.derivative_bounds()
    vmax, derivative = vmax[:, None], derivative[:, None]
    with torch.no_grad():
        b, k = model.b().numpy(), model.k().numpy()
    cases = [("same_forcing", initial, fhat),
             ("forcing_perturbation", initial, fhat * np.array([1., 1.1, .8, 1.2])),
             ("initial_and_forcing_perturbation", initial + .2, fhat * np.array([.9, 1., 1.1, 1.]))]
    results, station_rows = [], []
    for name, true_b, ftrue in cases:
        dense_edges = np.unique(np.concatenate([np.linspace(a, z, 4097) for a, z in itertools.pairwise(edges)]))
        widths = np.diff(dense_edges)
        mid = (dense_edges[:-1] + dense_edges[1:]) / 2
        idx = np.searchsorted(edges, mid, side="right") - 1
        with torch.no_grad():
            velocity = model.velocity(tensor(mid)).numpy()
        approximated = b + np.cumsum(widths[:, None, None] * velocity, axis=0)
        truth = true_b + true_k * np.cumsum(widths * ftrue[idx])[:, None, None]
        sampled_error = np.maximum(np.abs(b - true_b), np.max(np.abs(approximated - truth), axis=0))
        integral_error = derivative * np.sum(widths**2) / 4
        continuum_sampling_error = (vmax + true_k * ftrue.max()) * widths.max() / 2
        sup_upper = sampled_error + integral_error + continuum_sampling_error
        forcing_l1 = np.sum(np.diff(edges)[:, None, None] *
                            np.abs(k * fhat[:, None, None] - true_k * ftrue[:, None, None]), axis=0)
        initial_error = np.abs(b - true_b)
        for subdivisions in (8, 32, 128):
            R2 = np.zeros((3, 10))
            q_bound = np.zeros((3, 10))
            for i, (left, right) in enumerate(itertools.pairwise(edges)):
                delta = (right - left) / subdivisions
                nodes = left + (np.arange(subdivisions) + .5) * delta
                with torch.no_grad():
                    residual = model.velocity(tensor(nodes)).numpy() - k * fhat[i]
                R2 += delta * np.sum(residual**2, axis=0) / edges[-1]
                rmax = vmax + k * abs(fhat[i])
                lipschitz_g = 2 * rmax * derivative
                q_bound += lipschitz_g * subdivisions * delta**2 / (4 * edges[-1])
            residual_term = edges[-1] * np.sqrt(R2 + q_bound)
            bound = initial_error + residual_term + forcing_l1
            implemented_bound = bound + integral_error
            assert np.all(sup_upper <= bound + 1e-10), (name, subdivisions)
            dense_R2 = np.sum(widths[:, None, None] *
                              (velocity - k * fhat[idx, None, None])**2, axis=0) / edges[-1]
            assert np.all(np.abs(dense_R2 - R2) <= q_bound + 1e-10)
            results.append({"case": name, "subdivisions_per_smooth_segment": subdivisions,
                            "maximum_actual_sampled_error_mm": float(sampled_error.max()),
                            "maximum_actual_sup_upper_mm": float(sup_upper.max()),
                            "maximum_bound_mm": float(bound.max()),
                            "maximum_initial_term_mm": float(initial_error.max()),
                            "maximum_residual_term_mm": float(residual_term.max()),
                            "maximum_forcing_L1_term_mm": float(forcing_l1.max()),
                            "maximum_quadrature_bound_qN": float(q_bound.max()),
                            "maximum_output_integration_bound_mm": float(integral_error.max()),
                            "minimum_bound_margin_mm": float((bound - sup_upper).min()),
                            "pooled_max_bound_over_max_actual": float(bound.max() / sampled_error.max()),
                            "bound_holds_all_stations": True})
            for r in range(3):
                for j in range(10):
                    station_rows.append({"case": name, "quadrature_subdivisions": subdivisions,
                                         "roller": f"Roller {r+1}", "station": j+1,
                                         "initial_error": float(initial_error[r, j]),
                                         "R_N_squared": float(R2[r, j]), "q_N": float(q_bound[r, j]),
                                         "T_sqrt_residual_plus_quadrature": float(residual_term[r, j]),
                                         "forcing_L1": float(forcing_l1[r, j]),
                                         "actual_sampled_error": float(sampled_error[r, j]),
                                         "actual_sup_upper": float(sup_upper[r, j]),
                                         "bound": float(bound[r, j]),
                                         "implemented_bound": float(implemented_bound[r, j])})
    save_json("results/bound_checks.json", {
        "trained_model": "pinn_pilot.pt; actual Adam residual fit, not an assigned analytical function",
        "cases": results, "all_bounds_hold": True,
        "q_certificate": "On each constant-forcing segment, |v|<=softplus(|c|+sum|a|), |dv/dt|<=sum|a_i*b_i,time|. Thus |(r^2)'|<=2*(V+|Kf|)*D. q_N=sum L_k*Delta_k^2/(4T).",
        "quadrature_evidence": "Analytic weight-norm certificate; dense grid is only an additional diagnostic",
        "sup_evidence": "Dense endpoint error plus certified midpoint integral error and continuous Lipschitz interpolation error bounds the actual continuum sup.",
        "scope": "Same trained manufactured inverse PINN under three declared true initial/forcing scenarios; no field-accuracy certificate"})
    save_rows("results/bound_terms.csv", station_rows)
    print("BOUND_CHECKS_PASS", max(x["maximum_bound_mm"] for x in results), flush=True)


if __name__ == "__main__":
    main()
