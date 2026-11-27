"""Scenario wear-margin life, distinct from validated failure RUL."""
from __future__ import annotations

import json
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .clocks import exposures
from .common import PACKAGE, Json, observations, save_json, save_rows
from .restoration_sensitivity import restoration_grid, spatial_pattern

Array = NDArray[np.float64]
BASE_WEIGHT = np.array([15 / 7, 10 / 7, 1.])


class LifeScenario(TypedDict):
    axis: str
    weights: list[float]
    reading_offset_mm: float
    unknown_exposure: bool
    count_1: int
    count_2: int
    repair_mm_per_event: float
    pattern: str


def crossing_time(depth: Array, rate: Array, limit: float) -> float | None:
    """None denotes no crossing under a constant nonnegative rate."""
    depth, rate = np.asarray(depth, float), np.asarray(rate, float)
    if depth.shape != rate.shape or depth.size == 0:
        raise ValueError("Matching nonempty depth and rate arrays required")
    if not np.all(np.isfinite(depth)) or not np.all(np.isfinite(rate)):
        raise ValueError("Depths and rates must be finite")
    if np.any(depth < 0) or np.any(rate < 0) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Nonnegative depths/rates and a positive finite limit required")
    if np.any(depth >= limit):
        return 0.
    active = rate > 0
    return float(np.min((limit - depth[active]) / rate[active])) if np.any(active) else None


def repair_crossing(depth: Array, rate: Array, limit: float, repair: Array,
                    interval: float = 1000., horizon: float = 20000.) -> tuple[float | None, str]:
    """Evaluate first passage before each repair, then reduce depth with a zero floor."""
    first = crossing_time(depth, rate, limit)
    repair = np.asarray(repair, float)
    if (repair.shape != np.shape(depth) or np.any(repair < 0)
            or not np.all(np.isfinite(repair))):
        raise ValueError("Matching finite nonnegative repair required")
    if not np.isfinite(interval) or not np.isfinite(horizon) or interval <= 0 or horizon <= 0:
        raise ValueError("Positive finite repair interval and horizon required")
    if first == 0:
        return 0., "already_at_limit"
    if first is None:
        return None, "no_crossing_zero_rate"
    current, elapsed = np.asarray(depth, float).copy(), 0.
    while elapsed < horizon:
        duration = min(interval, horizon - elapsed)
        crossing = crossing_time(current, rate, limit)
        # A crossing at the repair instant still counts as first passage.
        if crossing is not None and crossing <= duration:
            return elapsed + crossing, "crossing"
        current = np.maximum(current + rate * duration - repair, 0.)
        elapsed += duration
    return None, "no_crossing_within_horizon"


def scenario_axes() -> list[LifeScenario]:
    """Vary one axis at a time; this is not a joint uncertainty distribution."""
    base: LifeScenario = {"axis": "baseline", "weights": BASE_WEIGHT.tolist(), "reading_offset_mm": 0.,
                          "unknown_exposure": False, "count_1": 1, "count_2": 2,
                          "repair_mm_per_event": 0., "pattern": "uniform"}
    scenarios = [base]
    for high in np.arange(1., 3.01, .25):
        for medium in np.arange(1., high + .01, .25):
            scenario = base.copy()
            scenario["axis"], scenario["weights"] = "ordered_weights", [float(high), float(medium), 1.]
            scenarios.append(scenario)
    for error in (-1., -.5, -.25, .25, .5, 1.):
        scenario = base.copy()
        scenario["axis"], scenario["reading_offset_mm"] = "reading_error", error
        scenarios.append(scenario)
    scenario = base.copy()
    scenario["axis"], scenario["unknown_exposure"] = "unknown_exposure", True
    scenarios.append(scenario)
    for counts, magnitude, pattern, _ in restoration_grid():
        scenario = base.copy()
        scenario["axis"], scenario["pattern"] = "restoration", pattern
        scenario["count_1"], scenario["count_2"] = counts
        scenario["repair_mm_per_event"] = magnitude
        scenarios.append(scenario)
    return scenarios


def run() -> Json:
    y = observations()
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    event = np.array(data["main_pressure_classifier"]["event_window_hours"]["24"])
    hours = np.diff(data["operating_hours_cumulative"])
    unknown = np.array(data["undecidable_hours_by_interval"])
    archived = json.loads((PACKAGE / "predictions/hard_pinn_seedwise.json").read_text())
    runs = [r for r in archived["runs"] if r["forcing"] == "three_level"]
    base_exposure = exposures()["three_level"][0]
    rows = []
    for fit in runs:
        # Despite its archival name, this rate multiplies EOH in the three-level fit.
        archived_K = np.asarray(fit["K_mm_per_active_hour"])
        reconstruction = np.asarray(fit["b_mm"]) + archived_K * exposures()["three_level"].sum()
        if not np.allclose(reconstruction, fit["prediction_mm"], atol=1e-7, rtol=0):
            raise ValueError("Archived rate units do not reproduce predictions")
        for number, scenario in enumerate(scenario_axes()):
            weight = np.asarray(scenario["weights"])
            offset = scenario["reading_offset_mm"]
            exposure = event @ weight
            duration = hours.copy()
            if scenario["unknown_exposure"]:
                # Assumed unit reference pressure in undecidable hours; not a physical bound.
                exposure += unknown * weight.max()
                duration += unknown
            net_increment = archived_K * base_exposure + 2 * offset
            repair = spatial_pattern(scenario["pattern"]) * scenario["repair_mm_per_event"]
            gross_increment = net_increment + scenario["count_1"] * repair
            mixes = {"repeat_interval_2": exposure[1] / duration[1],
                     "repeat_interval_1": exposure[0] / duration[0],
                     "pure_H_reference_pressure": weight[0],
                     "pure_M_reference_pressure": weight[1],
                     "pure_L_reference_pressure": 1., "stopped_no_exposure": 0.}
            start = y[2] + offset
            for interpretation in ("historical_net_rate_continuation",
                                   "assumed_gross_rate_no_future_repair",
                                   "assumed_gross_rate_explicit_future_repairs"):
                if interpretation.startswith("historical") and scenario["axis"] == "restoration":
                    continue
                if interpretation.endswith("repairs") and scenario["axis"] != "restoration":
                    continue
                increment = net_increment if interpretation.startswith("historical") else gross_increment
                for mix, eta in mixes.items():
                    rate = np.maximum(increment, 0) / exposure[0] * eta
                    for limit in (60., 70.):
                        for group, selection in (("all", slice(None)), ("roller_1", slice(0, 1)),
                                                 ("roller_2", slice(1, 2)), ("roller_3", slice(2, 3))):
                            depth_part, rate_part = start[selection], rate[selection]
                            if interpretation.endswith("repairs"):
                                life, status = repair_crossing(
                                    depth_part, rate_part, limit, repair[selection])
                            else:
                                life = crossing_time(depth_part, rate_part, limit)
                                status = ("no_crossing_zero_rate" if life is None else
                                          "already_at_limit" if life == 0 else "crossing")
                            rows.append({
                                "scenario": number, "axis": scenario["axis"], "seed": fit["seed"],
                                "interpretation": interpretation, "group": group,
                                "weight_H": float(weight[0]), "weight_M": float(weight[1]),
                                "reading_offset_mm": offset,
                                "unknown_exposure": scenario["unknown_exposure"],
                                "count_1": scenario["count_1"], "count_2": scenario["count_2"],
                                "repair_mm_per_event": scenario["repair_mm_per_event"],
                                "pattern": scenario["pattern"], "future_mix": mix,
                                "limit_mm": limit, "life_operating_hours": life, "status": status,
                                "negative_increment_projected": bool(np.any(increment < 0)),
                                "future_repair_interval_h": 1000. if interpretation.endswith("repairs") else None,
                                "future_repair_horizon_h": 20000. if interpretation.endswith("repairs") else None})
    envelopes = []
    for interpretation in sorted({r["interpretation"] for r in rows}):
        for limit in (60., 70.):
            subset = [r for r in rows if r["interpretation"] == interpretation
                      and r["limit_mm"] == limit and r["group"] == "all"]
            finite = [r["life_operating_hours"] for r in subset if r["life_operating_hours"] is not None]
            envelopes.append({"interpretation": interpretation, "limit_mm": limit,
                              "minimum_finite_hours": min(finite) if finite else None,
                              "maximum_finite_hours": max(finite) if finite else None,
                              "no_crossing_rows": sum(r["life_operating_hours"] is None for r in subset),
                              "scenario_rows": len(subset)})
    summary: Json = {
        "label": "Scenario envelope of conditional wear-margin life; not failure RUL or confidence intervals",
        "rows": len(rows), "seeds": sorted(r["seed"] for r in runs),
        "scenarios_per_seed": len(scenario_axes()), "envelopes_all_stations": envelopes,
        "assumptions": [
            "70 mm is the design wear limit used for modeled first crossing; 60 mm is an auxiliary sensitivity threshold",
            "At inspection, a position found near 70 mm triggers removal and off-site weld restoration of all three tires; modeled first crossing is not an observed trigger time or operating instruction",
            "The authors report a designer-stated 20000 actual operating-hour warranty for new tires from new installation; contract terms were not independently verified and no warranty is inferred for restored tires",
            "Conditional conversion to EOH and the separate future-path simulation horizon are not warranty terms or measured life",
            "The observed three-inspection cycle had no repairs; historical_net_rate_continuation retains its archival name but contains no actual weld restoration",
            "Gross scenarios add counterfactual first-interval restoration to fitted increments; they do not reconstruct repairs in the observed cycle",
            "Only restoration scenarios model future resets; per-event depth reduction every 1000 operating hours",
            "Counts for interval 2 are counterfactual scenario descriptors, not observed repairs or future event frequencies",
            "Future repair paths stop at 20000 hours; absence of crossing there does not imply infinite life",
            "Reading offsets are deterministic (-e,+e,+e) inspection perturbations for e=+/-.25,.5,1 mm",
            "Negative perturbed increments are projected to zero and flagged; no accuracy distribution assumed",
            "Unknown hours use assumed unit reference pressure and highest severity, not a verified bound",
            "Ordered weights use .25 steps over 1<=M<=H<=3; other axes vary separately",
            "Archived three-level seeds retain fitted net increments when weights change; no refitting to inspection 3",
            "Future pure mixes assume reference pressure; repeated historical mixes retain archived pressure averages",
            "No cost savings, optimum maintenance policy, or calibrated coverage is established"]}
    save_rows("revision/margin_life_scenarios.csv", rows)
    save_rows("revision/margin_life_envelopes.csv", envelopes)
    save_json("revision/margin_life_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(run())
