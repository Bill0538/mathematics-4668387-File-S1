"""Deterministic detector checks; run with python -m wear_reproduction.test_classifiers."""
import numpy as np
import torch

from .classifiers import (
    composite_detector,
    composite_events,
    detect,
    pressure_detector,
    regimes,
)
from .pinn_core import Forcing
from .rev_pinn import Model, residual
from .signal_kernels import _binseg_cpu_l2
from .synthetic_fixture import fixture


def test_threshold_crossings_and_invalid_reset() -> None:
    score = np.array([.5, 1., 2., 3., 2., np.nan, 3.])
    events = detect(score, np.array([1., 2., 3.]))
    assert [(e["index"], e["severity"]) for e in events] == [(2, "L"), (3, "M"), (4, "H"), (7, "H")]


def test_max_priority_expiry_across_shutdown() -> None:
    events = [{"index": 1, "severity": "M"}, {"index": 3, "severity": "H"},
              {"index": 5, "severity": "L"}]
    result = regimes(events, 200, 24)
    assert result[0] == 2 and result[1] == 1 and result[2] == 1
    assert np.all(result[3:147] == 0) and np.all(result[147:] == 2)


def test_pressure_coverage_and_shutdown_fixture() -> None:
    data = fixture()
    output = pressure_detector(data)
    assert output["score"][:4] == [None] * 4 and output["score"][4] is not None
    assert output["score"][300:480] == [None] * 180
    assert all(e["index"] <= 300 or e["index"] >= 481 for e in output["events"])
    assert all(e["available_day"] == e["index"] / 144 for e in output["events"])
    assert output["regime"][479] == 2
    assert sum(map(sum, output["E_HML"])) > 0


def test_composite_jump_severity_and_calendar_mapping() -> None:
    levels = [0., .5, 1.25, 3.]
    filtered = np.repeat(levels, 100)
    selected = np.r_[np.arange(100), np.arange(300, 600)]
    day = np.arange(600) / 144
    events = composite_events(filtered, selected, day, [100, 200, 300])
    assert [(e["index"], e["severity"]) for e in events] == [(300, "L"), (400, "M"), (500, "H")]
    assert events[0]["start_day"] == 300 / 144


def test_composite_threshold_boundaries() -> None:
    selected = np.arange(100)
    day = selected / 144
    events = [composite_events(np.r_[np.zeros(50), np.full(50, jump)],
                               selected, day, [50])[0] for jump in (.7, 1.5)]
    assert [event["severity"] for event in events] == ["M", "H"]


def test_composite_end_to_end_and_missing_active_signal() -> None:
    data = fixture()
    output = composite_detector(data)
    filtered = np.array(output["filtered_amwi"])
    assert len(output["active_indices"]) == 1020
    assert output["penalty"] == 2 * np.mean(np.diff(filtered)**2) / 2 * np.log(1020)
    assert output["events"] and all(not 300 <= e["index"] < 480 for e in output["events"])


def test_missing_active_signal_is_rejected() -> None:
    data = fixture()
    bad = data.buckets[0].model_copy(update={"journal_pressure": None})
    changed = data.model_copy(update={"buckets": (bad, *data.buckets[1:])})
    try:
        composite_detector(changed)
    except AssertionError:
        return
    raise AssertionError("Missing active signal was accepted")


def test_binary_segmentation_minimum_size() -> None:
    values = np.r_[np.zeros(40), np.ones(40)]
    points = _binseg_cpu_l2(values, 1., min_size=30)
    assert points == [40]


def test_soft_pinn_synthetic_residual_path() -> None:
    torch.manual_seed(11)
    forcing = Forcing(np.array([0., .3, 1., 1.4, 2.]), np.array([1., 1.5, .8, 2.]))
    model = Model(np.full((3, 10), 5.), 1., 1.)
    loss = residual(model, forcing.moments(128)) + model.increment(2., 128).mean()
    loss.backward()
    assert torch.isfinite(loss) and model.rate.nets[0][0].weight.grad is not None
    assert model.coefficient.nets[0][0].weight.grad is not None


def main() -> None:
    tests = [value for key, value in globals().items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"CLASSIFIER_TESTS_PASS {len(tests)}", flush=True)


if __name__ == "__main__":
    main()
