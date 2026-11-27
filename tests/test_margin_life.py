"""Behavioral first-passage tests, including repair paths and invalid inputs."""
import numpy as np
import pytest

from wear_reproduction.margin_life import crossing_time, repair_crossing, scenario_axes


def test_thresholds_and_limiting_station():
    depth, rate = np.array([40., 50.]), np.array([.02, .005])
    assert crossing_time(depth, rate, 60.) == 1000.
    assert crossing_time(depth, rate, 70.) == 1500.
    assert crossing_time(depth, 2 * rate, 60.) == 500.
    assert crossing_time(np.array([60.]), np.array([0.]), 60.) == 0.


def test_zero_rate_is_no_crossing():
    assert crossing_time(np.array([40.]), np.zeros(1), 60.) is None
    assert repair_crossing(np.array([40.]), np.zeros(1), 60., np.ones(1)) == (
        None, "no_crossing_zero_rate")


def test_repair_path_does_not_use_margin_over_rate():
    depth, rate = np.array([10.]), np.array([.02])
    assert crossing_time(depth, rate, 60.) == 2500.
    assert repair_crossing(depth, rate, 60., np.array([20.])) == (
        None, "no_crossing_within_horizon")
    life, status = repair_crossing(depth, rate, 60., np.array([5.]))
    assert life == 3000. and status == "crossing"


def test_repair_tie_counts_crossing_and_reset_never_negative():
    assert repair_crossing(np.array([40.]), np.array([.02]), 60., np.array([100.])) == (
        1000., "crossing")
    assert repair_crossing(np.array([1.]), np.array([.001]), 60., np.array([100.])) == (
        None, "no_crossing_within_horizon")


@pytest.mark.parametrize("depth,rate,limit", [
    ([-1.], [1.], 60.), ([1.], [-1.], 60.), ([1.], [np.nan], 60.),
    ([1., 2.], [1.], 60.), ([], [], 60.), ([1.], [1.], 0.)])
def test_invalid_crossing_inputs(depth, rate, limit):
    with pytest.raises(ValueError):
        crossing_time(np.array(depth), np.array(rate), limit)


@pytest.mark.parametrize("repair,interval,horizon", [
    ([-1.], 1000., 20000.), ([np.inf], 1000., 20000.),
    ([1.], 0., 20000.), ([1.], 1000., -1.), ([1., 2.], 1000., 20000.)])
def test_invalid_repair_inputs(repair, interval, horizon):
    with pytest.raises(ValueError):
        repair_crossing(np.array([1.]), np.array([.01]), 60.,
                        np.array(repair), interval, horizon)


def test_scenario_grid_retains_all_planned_axes():
    scenarios = scenario_axes()
    assert sum(s["axis"] == "ordered_weights" for s in scenarios) == 45
    assert sum(s["axis"] == "restoration" for s in scenarios) == 60
    assert {s["reading_offset_mm"] for s in scenarios} == {0., -.25, -.5, -1., .25, .5, 1.}
    assert any(s["unknown_exposure"] for s in scenarios)
    assert all(1 <= s["weights"][1] <= s["weights"][0] <= 3 for s in scenarios)
