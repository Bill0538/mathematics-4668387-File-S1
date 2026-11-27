import numpy as np
import pytest

from wear_reproduction.large_error_stress import run as run_large_error
from wear_reproduction.max_wear import max_wear
from wear_reproduction.shutdown_sensitivity import SCENARIOS, UNRECORDED_SHUTDOWN_HOURS, run as run_shutdown


def test_max_wear_uses_each_rollers_own_maximum_location() -> None:
    target = np.zeros((3, 10))
    target[:, 3] = [50.0, 40.0, 30.0]
    prediction = np.zeros((3, 10))
    prediction[:, 4] = [45.0, 42.0, 30.0]
    row = max_wear(target, prediction)
    assert [row["roller_1_max_error_mm"], row["roller_2_max_error_mm"], row["roller_3_max_error_mm"]] == [-5.0, 2.0, 0.0]
    assert row["max_underprediction_mm"] == 5.0
    assert row["set_max_error_mm"] == -5.0
    assert row["max_wear_rmse_mm"] == pytest.approx(np.sqrt((25 + 4) / 3))
    assert row["predicted_max_station_r1"] == 5


def test_shutdown_baseline_reproduces_table_4_and_respects_shutdown_caps() -> None:
    rows = run_shutdown()
    hard = {(r["composition"], r["scenario"], r["clock"]): r for r in rows if r["model"] == "hard_pinn"}
    assert hard[("interval_mean", "baseline", "operating")]["main_rmse_mm"] == pytest.approx(7.558, abs=5e-4)
    assert hard[("interval_mean", "baseline", "three_level")]["main_rmse_mm"] == pytest.approx(6.348, abs=5e-4)
    assert hard[("interval_mean", "baseline", "three_level")]["max_wear_rmse_mm"] == pytest.approx(6.435, abs=5e-4)
    for added in SCENARIOS.values():
        assert all(a <= cap for a, cap in zip(added, UNRECORDED_SHUTDOWN_HOURS))
    s4 = hard[("interval_mean", "S4", "operating")]
    assert s4["ratio"] == pytest.approx(s4["A2"] / (s4["A1"] + 24.0))


def test_large_error_stress_reproduces_table_d6_cell(tmp_path) -> None:
    payload = run_large_error(20000, tmp_path)
    cell = {(r["noise"], r["design"]): r["estimators"]["depth_unconstrained"]["success_le_0_25"]
            for r in payload["results"] if r["epsilon_mm"] == 0.5}
    assert cell[("independent", "nominal")] == pytest.approx(0.36990, abs=1e-12)
    assert cell[("independent", "pure_M")] == pytest.approx(0.39495, abs=1e-12)
    assert cell[("inspection_shared", "nominal")] == pytest.approx(0.10610, abs=1e-12)
    assert cell[("inspection_shared", "pure_M")] == pytest.approx(0.13695, abs=1e-12)
    large = {(r["epsilon_mm"], r["design"]): r["estimators"]["depth_unconstrained"]["success_le_0_25"]
             for r in payload["results"] if r["noise"] == "independent" and r["epsilon_mm"] >= 2}
    assert large == pytest.approx({(2.0, "nominal"): 0.03380, (2.0, "pure_M"): 0.04545,
                                   (3.0, "nominal"): 0.01450, (3.0, "pure_M"): 0.02045}, abs=1e-12)
