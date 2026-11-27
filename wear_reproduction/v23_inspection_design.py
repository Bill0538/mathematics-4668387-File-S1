"""Inspection design (Proposition 11) and verification for the v24 manuscript."""
import json
import sys
from itertools import product

import numpy as np

from .common import OUT, PACKAGE

inputs = json.loads((PACKAGE / "design/v23_inspection_inputs.json").read_text())
station = inputs["station"]
compat = inputs["compat"]
E = np.array(inputs["exposure_rows"])
adopted = np.array([15 / 7, 10 / 7, 1.0])
target = np.array(station["target_mm"])
predictions = {k: np.array(v) for k, v in station["predictions_mm"].items()}

rho_operating = compat["operating_ratio"]
rho_three = compat["classifiers"]["pressure"]["adopted_ratio"]
increment = (predictions["hard_pinn_three_level"] - predictions["hard_pinn_operating"]) / (rho_three - rho_operating)
anchor = predictions["hard_pinn_operating"] - increment * rho_operating
implied_pressure = (predictions["hard_pinn_pressure"] - anchor) / increment


def vertex(columns):
    u = increment[:, columns].ravel()
    return float(u @ (target[:, columns].ravel() - anchor[:, columns].ravel()) / (u @ u))


def hm(row):
    return np.asarray(row, dtype=float)[:2]


def relation_row(row, w):
    return hm(row) - float(np.asarray(row) @ w / (E[0] @ w)) * hm(E[0])


def sigma2(a, b):
    return float(np.linalg.svd(np.vstack([a, b]), compute_uv=False)[-1])


box = [np.array([h, m, 1.0]) for h, m in ((1, 1), (3, 1), (3, 3))]
hours = 1000.0
second_row = relation_row(E[1], adopted)
grid = []
for i in range(101):
    for j in range(101 - i):
        share = np.array([i / 100, j / 100, 1 - i / 100 - j / 100])
        new_row = hours * share
        s = sigma2(second_row, relation_row(new_row, adopted))
        worst = min(sigma2(relation_row(E[1], w), relation_row(new_row, w)) for w in box)
        grid.append({"share_H": share[0], "share_M": share[1], "share_L": round(float(share[2]), 2), "sigma2": s, "sigma2_worst_box": worst})
mixes = {"first_interval": E[0] / E[0].sum(), "second_interval": E[1] / E[1].sum(), "pooled": E.sum(0) / E.sum(),
         "pure_H": np.array([1.0, 0, 0]), "pure_M": np.array([0, 1.0, 0]), "pure_L": np.array([0, 0, 1.0])}
named = {k: {"share": v.tolist(), "sigma2": sigma2(second_row, relation_row(hours * v, adopted)),
             "sigma2_worst_box": min(sigma2(relation_row(E[1], w), relation_row(hours * v, w)) for w in box)} for k, v in mixes.items()}
best = max(grid, key=lambda g: g["sigma2"])
best_worst = max(grid, key=lambda g: g["sigma2_worst_box"])
weight_grid = np.array([[1 + i / 100, 1 + j / 100, 1.0]
                        for i in range(201) for j in range(i + 1)])
design_row = hours * np.array([best["share_H"], best["share_M"], best["share_L"]])
ratios = weight_grid @ E.T
rows_a = E[1, :2] - (ratios[:, 1] / ratios[:, 0])[:, None] * E[0, :2]
rows_b = design_row[:2] - ((weight_grid @ design_row) / ratios[:, 0])[:, None] * E[0, :2]
sampled_singular = np.linalg.svd(np.stack([rows_a, rows_b], axis=1), compute_uv=False)[:, -1]
minimum_index = int(sampled_singular.argmin())
weight_box_scan = {"step": 0.01, "points": len(weight_grid),
                   "minimum_sigma2": float(sampled_singular[minimum_index]),
                   "weights_at_minimum": weight_grid[minimum_index].tolist()}

b_high = relation_row(hours * np.array([1.0, 0, 0]), adopted)
b_medium = relation_row(hours * np.array([0, 1.0, 0]), adopted)
exact_high = float(-(second_row @ b_medium) / (second_row @ (b_high - b_medium)))
exact_share = np.array([exact_high, 1 - exact_high, 0])
exact_row = relation_row(hours * exact_share, adopted)
nominal_certificate = {
    "share": exact_share.tolist(),
    "sigma2": sigma2(second_row, exact_row),
    "upper_bound": float(np.linalg.norm(second_row)),
    "new_row_norm": float(np.linalg.norm(exact_row)),
    "orthogonality_residual": float(second_row @ exact_row),
}
assert np.linalg.norm(exact_row) >= np.linalg.norm(second_row)
assert np.isclose(nominal_certificate["sigma2"], nominal_certificate["upper_bound"])
continuous_certificates = {}
for label, mix in (("rounded_nominal", [0.15, 0.85, 0.0]), ("robust_grid_candidate", [0.13, 0.87, 0.0])):
    augmented = np.vstack([E, hours * np.array(mix)])
    vertex_values = []
    for w in box:
        B = np.vstack([relation_row(E[1], w), relation_row(augmented[2], w)])
        assert np.isclose(np.linalg.det(B), np.linalg.det(augmented) / (E[0] @ w))
        vertex_values.append({"weights": w.tolist(), "sigma2": float(np.linalg.svd(B, compute_uv=False)[-1])})
    continuous_certificates[label] = {
        "share": mix,
        "minimum_sigma2": min(v["sigma2"] for v in vertex_values),
        "vertices": vertex_values,
        "basis": "fixed nonsingular exposures, reference weight 1, affine inverse and convex operator norm",
    }

# Manufactured C.7 check: shared readings and an overdetermined relation system.
pilot_E = np.array([[1.0, 0, 1.0], [0, 1.0, 1.0], [0, 0, 1.0], [1.0, 1.0, 1.0]])
pilot_d = pilot_E @ adopted
pilot_depth = 5.0 + np.r_[0.0, np.cumsum(pilot_d)]
pilot_epsilon = 0.01
pilot_chi = 2 * pilot_epsilon
pilot_checks = []
for signs in product((-1.0, 1.0), repeat=len(pilot_depth)):
    observed_d = np.diff(pilot_depth + pilot_epsilon * np.array(signs))
    q_hat = observed_d[1:] / observed_d[0]
    Q = (observed_d[1:] + pilot_chi) / (observed_d[0] - pilot_chi)
    Gamma = (pilot_chi + Q * pilot_chi) / observed_d[0]
    assert np.all(np.abs(q_hat - pilot_d[1:] / pilot_d[0]) <= Gamma + 1e-12)
    B_hat = pilot_E[1:, :2] - q_hat[:, None] * pilot_E[0, :2]
    beta_hat = q_hat * pilot_E[0, 2] - pilot_E[1:, 2]
    D_B = float(np.linalg.norm(Gamma * np.linalg.norm(pilot_E[0, :2])))
    D_beta = float(np.linalg.norm(Gamma * abs(pilot_E[0, 2])))
    sigma_hat = float(np.linalg.svd(B_hat, compute_uv=False)[-1])
    assert sigma_hat > D_B
    estimated = np.linalg.lstsq(B_hat, beta_hat, rcond=None)[0]
    actual_error = float(np.linalg.norm(estimated - adopted[:2]))
    error_bound = (D_beta + D_B * 3 * np.sqrt(2)) / sigma_hat
    assert actual_error <= error_bound + 1e-12
    pilot_checks.append({"actual_weight_error": actual_error, "weight_error_bound": error_bound,
                         "least_squares_residual": float(np.linalg.norm(B_hat @ estimated - beta_hat))})
assert any(check["least_squares_residual"] > 1e-8 for check in pilot_checks)
repair_counterexample = [
    {"weights": [3, 2, 1], "restoration": [1, 1, 0], "net_increments": [2, 1, 1]},
    {"weights": [2.5, 1.5, 1], "restoration": [0.5, 0.5, 0], "net_increments": [2, 1, 1]},
]
for alternative in repair_counterexample:
    assert np.array_equal(np.array(alternative["weights"]) - np.array(alternative["restoration"]),
                          alternative["net_increments"])

limit = 70.0
frozen_max = predictions["hard_pinn_three_level"].max(1)
measured_max = target.max(1)
margin_distortion = ((limit - frozen_max) / (limit - measured_max) - 1).tolist()

result = {"hard_pinn_affine_check": {"implied_pressure_ratio_mean": float(implied_pressure.mean()), "implied_pressure_ratio_spread": float(implied_pressure.std()),
                                     "pressure_clock_ratio": float(E[1].sum() / E[0].sum())},
          "hard_pinn_vertices": {"main": vertex([3, 4, 5]), "all": vertex(list(range(10)))},
          "raw_increment_vertices": compat["required_ls_ratio"],
          "new_interval_hours": hours, "second_interval_relation_row": second_row.tolist(), "second_row_norm": float(np.linalg.norm(second_row)),
          "named_mixes": named, "best_adopted": best, "best_worst_box": best_worst, "grid": grid,
          "adopted_design_weight_box_scan": weight_box_scan,
          "nominal_optimality_certificate": nominal_certificate,
          "fixed_design_continuous_box_certificates": continuous_certificates,
          "unrecorded_restoration_counterexample": {"exposure": np.eye(3).tolist(), "coefficient": 1, "alternatives": repair_counterexample},
          "reading_to_weight_manufactured_check": {"epsilon_mm": pilot_epsilon, "restoration_error": 0, "exposure_error": 0, "checks": pilot_checks},
          "geometric_margin_distortion_70mm": {"frozen_max_mm": frozen_max.tolist(), "measured_max_mm": measured_max.tolist(), "relative_margin_inflation": margin_distortion}}
result["runtime_versions"] = {"python": sys.version.split()[0], "numpy": np.__version__}
(OUT / "v23_inspection_design.json").write_text(json.dumps(result, indent=1))
print("vertices", {k: round(v, 3) for k, v in result["hard_pinn_vertices"].items()}, "raw", {k: round(v, 3) for k, v in compat["required_ls_ratio"].items()})
print("affine check", {k: round(v, 5) for k, v in result["hard_pinn_affine_check"].items()})
for k, v in named.items():
    print(f"{k:16s} share {np.round(v['share'], 3)} sigma2 {v['sigma2']:.1f} worst {v['sigma2_worst_box']:.1f}")
print("best adopted", best, "\nbest worst-box", best_worst)
print("nominal certificate", nominal_certificate)
print("continuous minima", {k: v["minimum_sigma2"] for k, v in continuous_certificates.items()})
print("reading-to-weight manufactured checks", len(pilot_checks), "PASS")
print("margin inflation", [round(100 * x, 1) for x in margin_distortion], "frozen", frozen_max.round(1), "measured", measured_max.round(1))
