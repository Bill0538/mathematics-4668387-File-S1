"""Compare regenerated statistics with the archived revision calculations."""
from __future__ import annotations

import json
import math
from typing import Literal

from .common import OUT, PACKAGE, Json

Scope = Literal["statistics", "runs", "hard_runs"]
NON_NUMERICAL = frozenset({
    "environment", "input_and_code_sha256", "runtime_seconds",
    "fit_seconds", "inference_seconds",
})
IDENTITY = ("variant", "forcing", "penalty", "beta_per_mm",
            "spatial_weight", "residual_weight", "seed")


def scientific_view(payload: Json, scope: Scope = "statistics") -> Json:
    if not isinstance(payload, (dict, list)):
        raise TypeError("A result object or row list is required")
    if scope in ("runs", "hard_runs"):
        if not isinstance(payload, dict):
            raise TypeError("The hard-run comparison requires a result object")
        runs = payload["runs"]
        if not isinstance(runs, list):
            raise TypeError("The hard-run comparison requires a run list")
        payload = {"runs": runs if scope == "runs" else [
            r for r in runs if isinstance(r, dict) and r.get("variant") == "hard"]}
    return _without_timing(payload)


def _without_timing(value: Json) -> Json:
    if isinstance(value, dict):
        return {k: _without_timing(v) for k, v in value.items() if k not in NON_NUMERICAL}
    if isinstance(value, list):
        children = [_without_timing(v) for v in value]
        if children and all(isinstance(v, dict) for v in children):
            children.sort(key=lambda item: tuple(str(item.get(k, "")) for k in IDENTITY)
                          if isinstance(item, dict) else ())
        return children
    return value


def compare_values(actual: Json, expected: Json, path: str = "$") -> int:
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if type(actual) is not type(expected) or actual != expected:
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
        return 0
    if isinstance(expected, (int, float)):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise TypeError(f"{path}: a numeric value is required")
        if not (math.isfinite(actual) and math.isfinite(expected)):
            raise AssertionError(f"{path}: nonfinite comparison value")
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
        return 1
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: list length mismatch")
        return sum(compare_values(a, e, f"{path}[{i}]")
                   for i, (a, e) in enumerate(zip(actual, expected, strict=True)))
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        raise AssertionError(f"{path}: result keys differ")
    return sum(compare_values(actual[key], value, f"{path}.{key}")
               for key, value in expected.items())


def main() -> None:
    reference = json.loads((PACKAGE / "verification/revision_references.json").read_text())
    checked = 0
    for entry in reference["checks"]:
        payload = json.loads((OUT / "revision" / entry["file"]).read_text())
        actual = scientific_view(payload, entry["scope"])
        checked += compare_values(actual, entry["expected"], entry["file"])
    print(f"REVISION_COMPARISON_PASS files={len(reference['checks'])} values={checked}", flush=True)


if __name__ == "__main__":
    main()
