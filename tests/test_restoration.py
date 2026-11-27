"""Numerical contracts for restoration confounding and the information boundary."""
import numpy as np
import pytest

from wear_reproduction.restoration_sensitivity import (
    diagnostic,
    forward_scenario,
    gross_increments,
    restoration_grid,
    spatial_pattern,
)


def test_net_gross_identity_and_nonidentification():
    net = np.array([-2., 3.])
    for extra in (0., 5.):
        repair = np.maximum(-net, 0) + extra
        gross = gross_increments(net, repair)
        np.testing.assert_allclose(gross - repair, net)
        assert np.all(gross >= 0)
    assert gross_increments(net, np.array([2., 5.]))[1] == 8.


def test_operational_ratio_fixed_but_diagnostic_changes():
    net = np.ones((2, 3, 10))
    net[1] *= 3
    first = diagnostic(net, np.zeros_like(net), np.array([2., 4.]))
    second = diagnostic(net, np.ones_like(net), np.array([2., 4.]))
    assert first["operational_A2_over_A1"] == second["operational_A2_over_A1"] == 2
    assert first["retrospective_corrected_target_ratio"] == 3
    assert second["retrospective_corrected_target_ratio"] == 2
    assert not first["stable_K_exactly_compatible"]
    assert second["stable_K_exactly_compatible"]


def test_known_repair_stable_K_and_changed_K():
    repair = np.ones((2, 3, 10))
    readings = np.array([np.full((3, 10), x) for x in (10., 11., 14.)])
    predicted, feasible = forward_scenario(readings, repair, np.array([1., 2.]))
    np.testing.assert_allclose(predicted, readings[2])
    assert feasible
    changed, _ = forward_scenario(readings, repair, np.array([1., 2.]), 1.2)
    np.testing.assert_allclose(changed - predicted, .8)
    readings[2] += 100
    np.testing.assert_allclose(forward_scenario(readings, repair, np.array([1., 2.]))[0], predicted)


def test_planned_grid_includes_main_zone_and_incompatible_cases():
    assert len(list(restoration_grid())) == 60
    assert np.all(spatial_pattern("outer_first")[:, 3:6] > 0)
    y = np.array([np.full((3, 10), x) for x in (10., 9., 12.)])
    assert not forward_scenario(y, np.zeros((2, 3, 10)), np.ones(2))[1]


@pytest.mark.parametrize("repair", [np.array([-1.]), np.array([np.nan]), np.ones(2)])
def test_invalid_restoration(repair):
    with pytest.raises(ValueError):
        gross_increments(np.ones(1), repair)


def test_invalid_exposure_and_factor():
    y = np.ones((3, 3, 10))
    for exposure, factor in ((np.array([0., 1.]), 1.), (np.ones(2), -1.)):
        with pytest.raises(ValueError):
            forward_scenario(y, np.zeros((2, 3, 10)), exposure, factor)
