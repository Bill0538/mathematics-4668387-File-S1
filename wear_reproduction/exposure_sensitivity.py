# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.1.3", "scipy==1.15.3", "pydantic==2.10.3"]
# ///
"""Export aggregate exposure scenarios or replay their prediction comparisons.

Custodian: python -m wear_reproduction.exposure_sensitivity /path/to/forcing_24.npz
Released aggregates: python -m wear_reproduction.exposure_sensitivity
"""
from __future__ import annotations

import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TypedDict

import numpy as np
from numpy.typing import NDArray

from .classifiers import detect, regimes
from .common import OUT, PACKAGE, FloatArray, observations
from .revision_metrics import ErrorRow, archived_error_rows, error_rows, reference_fits

WEIGHTS: Final = np.array([15 / 7, 10 / 7, 1.0])
QUANTILES: Final = ((0.75, 0.90, 0.98), (0.70, 0.85, 0.95), (0.80, 0.93, 0.99))
WINDOWS: Final = (1, 6, 12, 24, 48, 72)


class ExposureInput(TypedDict):
    name: str
    kind: str
    settings: list[float]
    exposure: list[float]
    regime_exposure: list[list[float]]
    event_counts_hml: list[int]


class PredictionRow(ErrorRow):
    scenario: str
    kind: str
    ratio: float


def aggregate_exposure(day: FloatArray, exposure: FloatArray, regime: NDArray[np.int64]) -> FloatArray:
    return np.asarray([[exposure[(day >= low) & (day < high) & (regime == level)].sum()
                        for level in range(3)] for low, high in ((0, 65), (65, 291))])


def aggregate_inputs(path: Path) -> list[ExposureInput]:
    with np.load(path, allow_pickle=False) as data:
        day, duration = data["day"], data["dt_hours"]
        score, pressure, pressure_exposure = data["score"], data["pressure_ratio"], data["pressure_exposure"]
        if not (day.shape == duration.shape == score.shape == pressure.shape == pressure_exposure.shape):
            raise RuntimeError("The timeline arrays must have matching shapes")
        if not np.allclose(np.diff(day), 1 / 144, atol=1e-12, rtol=0):
            raise RuntimeError("The timeline must retain its regular ten-minute calendar grid")
        if not np.all(np.isfinite(duration)) or np.any(duration < 0):
            raise RuntimeError("Active durations must be finite and nonnegative")
        if not np.all(np.isfinite(pressure)) or np.any(pressure < 0):
            raise RuntimeError("Normalized pressure must be finite and nonnegative")
        train = (day >= 0) & (day < 65)
        cases: list[ExposureInput] = []
        for qi, quantiles in enumerate(QUANTILES):
            thresholds = np.quantile(score[train & np.isfinite(score)], quantiles)
            events = detect(score, thresholds)
            counts = [int(sum(e["severity"] == label and 0 <= day[0] + e["index"] / 144 < 291
                             for e in events)) for label in ("H", "M", "L")]
            for window in WINDOWS if qi == 0 else (24,):
                assignment = regimes(events, len(day), window)
                matrix = aggregate_exposure(day, pressure_exposure, assignment)
                cases.append(ExposureInput(name=f"q{qi}_window_{window}", kind="event_window",
                             settings=[*quantiles, float(window)], exposure=(matrix @ WEIGHTS).tolist(),
                             regime_exposure=matrix.tolist(), event_counts_hml=counts))
        for gamma in range(5):
            weighted = duration * pressure ** gamma
            totals = [float(weighted[(day >= lo) & (day < hi)].sum()) for lo, hi in ((0, 65), (65, 291))]
            cases.append(ExposureInput(name=f"pressure_power_{gamma}", kind="pressure_power",
                         settings=[float(gamma)], exposure=totals, regime_exposure=[], event_counts_hml=[]))
    return cases


def prediction_rows(inputs: list[ExposureInput]) -> list[PredictionRow]:
    target, fits = observations()[2], reference_fits()
    rows: list[PredictionRow] = []
    for case in inputs:
        first, second = case["exposure"]
        if first <= 0 or second < 0:
            raise RuntimeError("Scenario exposures require a positive calibration interval")
        ratio = second / first
        for model, fit in fits.items():
            for score in error_rows(target, fit.predict(ratio), model):
                rows.append(PredictionRow(**score, scenario=case["name"], kind=case["kind"], ratio=ratio))
    return rows


def ordered_weight_inputs(inputs: list[ExposureInput]) -> list[ExposureInput]:
    base = next(case for case in inputs if case["name"] == "q0_window_24")
    matrix = np.asarray(base["regime_exposure"])
    cases: list[ExposureInput] = []
    for high in np.arange(1.0, 3.001, 0.25):
        for medium in np.arange(1.0, high + 0.001, 0.25):
            weight = np.array([high, medium, 1.0])
            cases.append(ExposureInput(name=f"weight_{high:g}_{medium:g}", kind="ordered_weight",
                         settings=weight.tolist(), exposure=(matrix @ weight).tolist(),
                         regime_exposure=matrix.tolist(), event_counts_hml=base["event_counts_hml"]))
    return cases


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    output = OUT / "revision"
    output.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        cases = aggregate_inputs(Path(sys.argv[1]))
        (output / "exposure_inputs.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    else:
        cases = json.loads((PACKAGE / "data/revision_exposure_inputs.json").read_text())
    cases.extend(ordered_weight_inputs(cases))
    rows = prediction_rows(cases)
    write_csv(output / "exposure_sensitivity.csv", rows)
    write_csv(output / "station_roller_seed_metrics.csv", list(archived_error_rows()))
    summary = [r for r in rows if r["model"] == "hard_pinn" and r["group"] in ("main", "all")]
    (output / "exposure_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"EXPOSURE_SENSITIVITY_PASS scenarios={len(cases)} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
