import pytest

from wear_reproduction.compare_revision import compare_values, scientific_view


def test_changed_prediction_is_detected_after_timing_is_removed() -> None:
    reference = scientific_view({"fit_seconds": 2.0, "prediction_mm": [4.0, 9.0]})
    actual = scientific_view({"fit_seconds": 40.0, "prediction_mm": [4.0, 9.1]})
    with pytest.raises(AssertionError, match="prediction_mm"):
        compare_values(actual, reference)


def test_small_roundoff_does_not_change_the_numeric_scope() -> None:
    assert compare_values({"rmse_mm": 6.35 + 1e-12}, {"rmse_mm": 6.35}) == 1
    rows = [{"scenario": "fixed", "rmse_mm": 6.35, "runtime_seconds": 1.}]
    assert scientific_view(rows) == [{"scenario": "fixed", "rmse_mm": 6.35}]
    with pytest.raises(AssertionError, match="keys differ"):
        compare_values({"rmse_mm": 6.35, "bias_mm": 0.0}, {"rmse_mm": 6.35})


def test_nonfinite_values_and_boolean_numeric_substitution_fail() -> None:
    with pytest.raises(AssertionError, match="nonfinite"):
        compare_values(float("nan"), 0.0)
    with pytest.raises(TypeError, match="numeric"):
        compare_values(True, 1)


def test_public_hard_scope_retains_all_hard_seeds_without_claiming_soft_retraining() -> None:
    one = {"variant": "hard", "seed": 11, "objective": .1, "fit_seconds": 1.0}
    two = {"variant": "hard", "seed": 23, "objective": .2, "fit_seconds": 2.0}
    private = {"variant": "soft", "seed": 11, "objective": .3}
    expected = scientific_view({"runs": [one, two]}, "hard_runs")
    assert compare_values(scientific_view({"runs": [private, two, one]}, "hard_runs"), expected) == 4
    with pytest.raises(AssertionError, match="length"):
        compare_values(scientific_view({"runs": [private, one]}, "hard_runs"), expected)
