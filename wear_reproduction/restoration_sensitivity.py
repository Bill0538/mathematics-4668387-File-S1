"""Fixed restoration scenarios; retrospective diagnostics are not forecasts."""
from __future__ import annotations

import itertools
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .clocks import exposures
from .common import Json, exact_fit, observations, save_json, save_rows

Array = NDArray[np.float64]
MAGNITUDES = (0., .25, .5, 1., 2.)
COUNTS = tuple(itertools.product((1, 2), (2, 3)))


class RestorationDiagnostic(TypedDict):
    operational_A2_over_A1: float
    retrospective_corrected_target_ratio: float | None
    stable_K_exactly_compatible: bool
    stable_K_increment_rmse_mm: float
    gross_total_mm: float


def spatial_pattern(name: str) -> Array:
    """All patterns allow restoration in stations 4--6, including outer-first."""
    if name == "uniform":
        return np.ones((3, 10))
    if name == "outer_first":
        result = np.ones((3, 10))
        result[:, 3:6] = .5
        return result
    if name == "roller_differential":
        return np.broadcast_to(np.array([.5, 1., 1.5])[:, None], (3, 10)).copy()
    raise ValueError("Unknown restoration pattern")


def restoration_grid():
    """Amounts are illustrative assumptions, never empirical bounds."""
    for counts, magnitude, pattern in itertools.product(
            COUNTS, MAGNITUDES, ("outer_first", "uniform", "roller_differential")):
        fixed = np.array(counts)[:, None, None] * magnitude * spatial_pattern(pattern)
        yield counts, magnitude, pattern, fixed


def gross_increments(net: Array, restoration: Array) -> Array:
    net, restoration = np.asarray(net, float), np.asarray(restoration, float)
    if net.shape != restoration.shape or not np.all(np.isfinite(net)):
        raise ValueError("Finite net increments and matching restoration shape required")
    if not np.all(np.isfinite(restoration)) or np.any(restoration < 0):
        raise ValueError("Restoration must be finite and nonnegative")
    return net + restoration


def diagnostic(net: Array, additional: Array, exposure: Array) -> RestorationDiagnostic:
    """The minimum correction uses both intervals, so it is retrospective only."""
    exposure = np.asarray(exposure, float)
    if exposure.shape != (2,) or np.any(exposure <= 0) or not np.all(np.isfinite(exposure)):
        raise ValueError("Two positive finite exposures required")
    corrected = gross_increments(net, np.maximum(-net, 0) + additional)
    required = (float(corrected[1].sum() / corrected[0].sum())
                if corrected[0].sum() > 0 else None)
    residual = corrected[1] - corrected[0] * exposure[1] / exposure[0]
    return {"operational_A2_over_A1": float(exposure[1] / exposure[0]),
            "retrospective_corrected_target_ratio": required,
            "stable_K_exactly_compatible": bool(np.allclose(residual, 0, atol=1e-9, rtol=0)),
            "stable_K_increment_rmse_mm": float(np.sqrt(np.mean(residual**2))),
            "gross_total_mm": float(corrected.sum())}


def forward_scenario(readings: Array, restoration: Array, exposure: Array,
                     future_K_factor: float = 1.) -> tuple[Array, bool]:
    """Fit only inspections 1--2; fixed future repair never uses inspection 3."""
    if np.shape(readings) != (3, 3, 10) or not np.all(np.isfinite(readings)):
        raise ValueError("Expected finite inspection, roller, station readings")
    if np.any(np.asarray(readings) < 0):
        raise ValueError("Depths must be nonnegative")
    if np.shape(exposure) != (2,) or np.any(np.asarray(exposure) <= 0):
        raise ValueError("Two positive exposures required")
    if not np.all(np.isfinite(exposure)) or not np.isfinite(future_K_factor) or future_K_factor < 0:
        raise ValueError("Finite exposure and nonnegative future K factor required")
    corrected = gross_increments(np.diff(readings, axis=0), restoration)
    prefix = readings[:2].copy()
    prefix[1] += restoration[0]
    fit = exact_fit(prefix)
    prediction = fit.predict(float(exposure[1] / exposure[0]) * future_K_factor)
    return prediction - restoration.sum(axis=0), bool(np.all(corrected[0] >= 0))


def run() -> Json:
    y = observations()
    net = np.diff(y, axis=0)
    diagnostics, rows = [], []
    groups = {"all": np.arange(10), "main": np.arange(3, 6),
              "outer": np.array([0, 1, 2, 6, 7, 8, 9])}
    for counts, magnitude, pattern, fixed in restoration_grid():
        for clock, exposure in exposures().items():
            if clock == "calendar":
                continue
            label = {"count_1": counts[0], "count_2": counts[1],
                     "extra_mm_per_event": magnitude, "pattern": pattern, "clock": clock}
            for roller in range(3):
                for zone, stations in groups.items():
                    diagnostics.append({**label, "kind": "retrospective_minimum_plus_extra",
                                        "roller": roller + 1, "zone": zone,
                                        **diagnostic(net[:, roller, stations],
                                                     fixed[:, roller, stations], exposure)})
            for factor in (.8, 1., 1.2):
                prediction, feasible = forward_scenario(y, fixed, exposure, factor)
                for roller in range(3):
                    for zone, stations in groups.items():
                        error = prediction[roller, stations] - y[2, roller, stations]
                        rows.append({**label, "kind": "fixed_repair_conditional_forward",
                                     "future_K_factor": factor, "roller": roller + 1,
                                     "zone": zone, "training_gross_nonnegative": feasible,
                                     "negative_predicted_depth": bool(np.any(prediction < 0)),
                                     "rmse_mm": float(np.sqrt(np.mean(error**2))),
                                     "mae_mm": float(np.mean(np.abs(error))),
                                     "bias_mm": float(error.mean())})
    summary: Json = {
        "label": "Illustrative scenario sensitivity; no measured restoration bounds or confidence claims",
        "identity": "net = gross - R; arbitrary additional R leaves gross K unidentified",
        "negative_increment_counts": [int((x < 0).sum()) for x in net],
        "minimum_restoration_totals_mm": np.maximum(-net, 0).sum(axis=(1, 2)).tolist(),
        "positive_increments_rule_out_repair": False,
        "diagnostic_rows": len(diagnostics), "forward_rows": len(rows),
        "diagnostic_exactly_compatible_rows": sum(r["stable_K_exactly_compatible"] for r in diagnostics),
        "forward_training_incompatible_rows": sum(not r["training_gross_nonnegative"] for r in rows),
        "protocol": [
            "Counts (1 or 2, 2 or 3); extra/event 0,.25,.5,1,2 mm; fixed spatial patterns",
            "Outer-first assigns half amplitude to main stations; differential roller factors .5,1,1.5",
            "Retrospective correction includes interval-2 negative increments; never used to choose forecasts",
            "Forward fit uses fixed interval-1 repair only; constrained fit retained when assumptions conflict",
            "Future K factors .8,1,1.2 are illustrative changes, not validated post-weld coefficients",
            "Forward gross prediction subtracts cumulative assumed repair before net-depth evaluation"]}
    save_rows("revision/restoration_diagnostics.csv", diagnostics)
    save_rows("revision/restoration_forward.csv", rows)
    save_json("revision/restoration_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(run())
