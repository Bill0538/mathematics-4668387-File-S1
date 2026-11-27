import json
from pathlib import Path

import numpy as np
import pytest

from wear_reproduction.classifiers import detect, regimes
from wear_reproduction.exposure_sensitivity import aggregate_exposure, aggregate_inputs
from wear_reproduction.revision_metrics import error_rows


def test_event_becomes_active_after_its_trigger_bucket() -> None:
    scores = np.array([0.0, 4.0, 0.0])
    events = detect(scores, np.array([1.0, 2.0, 3.0]))
    assert regimes(events, 3, 1).tolist() == [2, 2, 0]


def test_calendar_persistence_expires_during_shutdown() -> None:
    events = [{"index": 1, "severity": "H"}]
    assert regimes(events, 9, 1).tolist() == [2, 0, 0, 0, 0, 0, 0, 2, 2]


def test_exposure_partitions_intervals_and_regimes_without_counting_shutdown() -> None:
    day = np.array([0.0, 1.0, 64.0, 65.0, 66.0, 291.0])
    exposure = np.array([1.0, 0.0, 2.0, 3.0, 4.0, 99.0])
    regime = np.array([0, 0, 1, 0, 2, 2])
    assert aggregate_exposure(day, exposure, regime).tolist() == [[1.0, 2.0, 0.0], [3.0, 0.0, 4.0]]


def test_partial_roller_and_station_scores_preserve_signed_error() -> None:
    target = np.ones((3, 10))
    prediction = target.copy()
    prediction[1, 4] = -2.0
    scores = {r["group"]: r for r in error_rows(target, prediction, "control")}
    assert scores["roller_2_station_5"]["bias_mm"] == -3.0
    assert scores["main"]["rmse_mm"] == 1.0
    assert scores["outer"]["rmse_mm"] == 0.0


def test_custodian_input_rejects_a_removed_calendar_bucket(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npz"
    np.savez(path, day=np.array([0.0, 2 / 144]), dt_hours=np.ones(2),
             score=np.ones(2), pressure_ratio=np.ones(2), pressure_exposure=np.ones(2))
    with pytest.raises(RuntimeError, match="calendar grid"):
        aggregate_inputs(path)


def test_exported_scenario_counts_and_exposures_are_json_values(tmp_path: Path) -> None:
    path = tmp_path / "timeline.npz"
    np.savez(path, day=np.arange(10) / 144, dt_hours=np.ones(10) / 6,
             score=np.arange(10, dtype=float), pressure_ratio=np.ones(10),
             pressure_exposure=np.ones(10) / 6)
    exported = json.loads(json.dumps(aggregate_inputs(path), allow_nan=False))
    assert exported[0]["event_counts_hml"] == [1, 0, 1]
    assert sum(exported[0]["regime_exposure"][0]) == pytest.approx(10 / 6)
