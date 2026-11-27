"""Monte Carlo check of the nominal inspection design (Section 5.9) under reading error.

Assumptions match Proposition 11: valid restoration-corrected gross increments, stable
station coefficients and the adopted weights. Coefficients come from the positive
first-interval increments of Appendix A; readings receive independent uniform errors.
"""
import json

import numpy as np

from .common import OUT, PACKAGE

E = np.array(json.loads((PACKAGE / "design/v23_inspection_inputs.json").read_text())["exposure_rows"], dtype=float)
w_true = np.array([15 / 7, 10 / 7, 1.0])
mix = np.array([0.14900473, 0.85099527, 0.0])
inspection1 = np.array([[24, 33, 29, 31, 27, 23, 20, 17, 14, 7], [23, 29, 28, 28.5, 26, 20, 16, 13, 11, 5.5],
               [26, 31, 25, 27, 25, 22, 18, 15, 14, 8]], dtype=float)
inspection2 = np.array([[23.5, 32.2, 30.5, 38, 33.5, 25.3, 21.5, 18.1, 19, 9.5], [22, 29, 30.5, 31, 30, 22, 19, 16.2, 15, 9.5],
               [26, 31.2, 27.7, 33.8, 29.5, 25.5, 22.5, 19.5, 15.7, 11.8]], dtype=float)
y0 = inspection1
d1 = inspection2 - inspection1
zones = {"main zone (9 stations)": np.zeros_like(d1, bool), "all positive stations": d1 > 0}
zones["main zone (9 stations)"][:, 3:6] = True


def estimate(dhat, rows):
    q = (dhat[:, :1] * dhat[:, 1:]).sum(0) / (dhat[:, 0] ** 2).sum()
    B = np.stack([rows[m, :2] - q[m - 1] * rows[0, :2] for m in (1, 2)])
    beta = np.array([q[m - 1] * rows[0, 2] - rows[m, 2] for m in (1, 2)])
    return np.linalg.solve(B, beta)


rng = np.random.default_rng(20261014)
reps = 20000
results = []
for zone, mask in zones.items():
    K = d1[mask] / (E[0] @ w_true)
    base = y0[mask]
    for hours in (1000.0, 3000.0, 10000.0):
        rows = np.vstack([E, hours * mix])
        A = rows @ w_true
        truth = base[:, None] + np.cumsum(np.outer(K, A), axis=1)
        clean = np.column_stack([base, truth])
        for eps in (0.0, 0.25, 0.5, 1.0):
            err = np.empty(reps)
            inside = np.empty(reps, bool)
            for r in range(reps if eps else 1):
                y = clean + rng.uniform(-eps, eps, clean.shape)
                w = estimate(np.diff(y, axis=1), rows)
                err[r] = np.linalg.norm(w - w_true[:2])
                inside[r] = 1 <= w[1] <= w[0] <= 3
            n = reps if eps else 1
            results.append({"zone": zone, "new_interval_hours": hours, "reading_error_mm": eps,
                            "median_weight_error": float(np.median(err[:n])),
                            "p90_weight_error": float(np.quantile(err[:n], 0.9)),
                            "share_within_0_25": float(np.mean(err[:n] <= 0.25)),
                            "share_in_ordered_box": float(np.mean(inside[:n]))})
(OUT / "v25_design_montecarlo.json").write_text(json.dumps({"replicates": reps, "seed": 20261014, "results": results}, indent=1))
for r in results:
    print(f"{r['zone']:24s} {r['new_interval_hours']:6.0f} h eps {r['reading_error_mm']:.2f}: "
          f"median {r['median_weight_error']:.3f} p90 {r['p90_weight_error']:.3f} "
          f"<=0.25 {r['share_within_0_25']:.3f} box {r['share_in_ordered_box']:.3f}")
