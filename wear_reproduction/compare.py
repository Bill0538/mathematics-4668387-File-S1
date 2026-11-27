"""Compare regenerated outputs against immutable released archives."""
from __future__ import annotations

import json
import platform
from importlib.metadata import version

from .common import OUT, PACKAGE, save_json


def compare(actual, expected, *, skip=()) -> dict:
    differences = []
    mismatches = []
    def visit(a, e, path):
        if path in skip:
            return
        if isinstance(e, bool) or e is None or isinstance(e, str):
            if a != e:
                mismatches.append(path)
        elif isinstance(e, (float, int)):
            differences.append(abs(float(a) - float(e)))
        elif isinstance(e, list):
            assert len(a) == len(e), path
            for i, (av, ev) in enumerate(zip(a, e, strict=True)):
                visit(av, ev, f"{path}/{i}")
        else:
            for key, value in e.items():
                assert key in a, f"Missing {path}/{key}"
                visit(a[key], value, f"{path}/{key}")
    visit(actual, expected, "")
    maximum = max(differences, default=0.)
    assert maximum < 1e-9 and not mismatches, (maximum, mismatches[:10])
    return {"max_abs_difference": maximum, "numeric_values_compared": len(differences),
            "bit_identical_numeric_values": maximum == 0., "skipped_paths": list(skip)}


def load(path):
    return json.loads(path.read_text())


def main() -> None:
    fresh = load(OUT / "results/rev/r1_runs.json")["runs"]
    stored = load(PACKAGE / "predictions/hard_pinn_seedwise.json")["runs"]
    keyed = {(r["forcing"], r["seed"]): r for r in fresh}
    report = {"environment": {"python": platform.python_version(),
              **{name: version(name) for name in ("numpy", "scipy", "pydantic", "torch")}},
              "hard_predictions_by_clock": {}, "hard_fit_fields": {}, "table3_by_estimator": {},
              "hard_fields_by_clock": {},
              "manufactured": {}, "additional_diagnostics": {}}
    for clock in ("operating", "pressure", "two_level", "three_level"):
        groups = [r for r in stored if r["forcing"] == clock]
        report["hard_predictions_by_clock"][clock] = compare(
            [keyed[(clock, r["seed"])]["prediction_mm"] for r in groups],
            [r["prediction_mm"] for r in groups])
        report["hard_fit_fields"][clock] = compare(
            [{k: keyed[(clock, r["seed"])][k] for k in r} for r in groups], groups)
        report["hard_fields_by_clock"][clock] = {
            field: compare([keyed[(clock, r["seed"])][field] for r in groups],
                           [r[field] for r in groups])
            for field in ("b_mm", "K_mm_per_active_hour", "training_mse_mm2")}
    actual, expected = load(OUT / "station_rmse.json"), load(PACKAGE / "predictions/station_metrics.json")
    for estimator in ("hard_pinn", "exact", "curvature", "shared_shape"):
        keys = [key for key in expected["main_zone_rmse_mm"] if key.startswith(estimator + "_")]
        # Rankings across nearly tied models depend on the last summation bits; compare metrics, not ranks.
        metrics = [key for key in expected if key.endswith(("_mm", "_percent")) and isinstance(expected[key], dict)]
        a = {m: {key: actual[m][key] for key in keys} for m in metrics}
        e = {m: {key: expected[m][key] for key in keys} for m in metrics}
        report["table3_by_estimator"][estimator] = compare(a, e)
    report["soft_metrics_scope"] = "Stored soft predictions rescored only; no field soft fit regenerated"
    for name in ("identifiability", "forward_checks", "bound_checks"):
        skip = ("/reused_event_kernel_sha256",) if name == "forward_checks" else ()
        report["manufactured"][name] = compare(load(OUT / f"results/{name}.json"),
                                                load(PACKAGE / f"verification/{name}.json"), skip=skip)
    for name in ("v14_bounds", "v14_compat", "v21_classifier_compat"):
        report["additional_diagnostics"][name] = compare(load(OUT / f"{name}.json"),
                                                         load(PACKAGE / f"design/{name}.json"))
    report["pilot_checkpoint"] = "Original manufactured pilot tensors restored losslessly from pilot_state.json"
    report["classifier_transfer"] = compare(load(OUT / "classifier_transfer.json"),
                                             load(PACKAGE / "verification/classifier_transfer.json"))
    report["inspection_design"] = compare(load(OUT / "v23_inspection_design.json"),
                                           load(PACKAGE / "design/v23_inspection_design.json"))
    report["monte_carlo"] = compare(load(OUT / "v25_design_montecarlo.json"),
                                     load(PACKAGE / "design/v25_design_montecarlo.json"))
    report["hash_exception"] = "The anonymized vendored event kernel has a different source hash; all its numerical checks are compared"
    save_json("comparison.json", report)
    print("COMPARISON_PASS " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
