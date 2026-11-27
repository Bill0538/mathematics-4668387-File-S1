"""Classifier-weight compatibility (Theorem 3, Corollary 3) and main-zone boundary sensitivity for paper1 v21."""
import json

import numpy as np

from .common import OUT, PACKAGE, observations

readings = observations().transpose(1, 0, 2)
d1, d2 = readings[:, 1] - readings[:, 0], readings[:, 2] - readings[:, 1]
data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
classifiers = {"pressure": np.array(data["main_pressure_classifier"]["event_window_hours"]["24"]),
               "composite": np.array(data["alternative_composite_classifier"]["E_24h"])}
hours = np.diff(data["operating_hours_cumulative"])
operating_ratio = hours[1] / hours[0]
admissible_operating = (1.918, 2.426)
scenario = (admissible_operating[0] / operating_ratio, admissible_operating[1] / operating_ratio)
adopted = np.array([15 / 7, 10 / 7, 1.0])
zones = {"main": [3, 4, 5], "all": list(range(10))}


def ratio(E, w):
    return float(E[1] @ w / (E[0] @ w))


def ls_ratio(columns):
    a, b = d1[:, columns].ravel(), d2[:, columns].ravel()
    return float(a @ b / (a @ a))


def exact_rmse(rho, columns):
    return float(np.sqrt(np.mean((rho * d1[:, columns] - d2[:, columns]) ** 2)))


box = [np.array([h, m, 1.0]) for h, m in ((1, 1), (3, 1), (3, 3))]
cone = {"vertex": np.array([1.0, 1, 1]), "ray_H": np.array([1.0, 0, 0]), "ray_HM": np.array([1.0, 1, 0])}
required = {z: ls_ratio(c) for z, c in zones.items()}
result = {"required_ls_ratio": required, "operating_ratio": operating_ratio, "undecidable_scenario_factor": scenario, "classifiers": {}}
for name, E in classifiers.items():
    box_values = [ratio(E, w) for w in box]
    cone_values = {k: ratio(E, w) for k, w in cone.items()}
    item = {"exposure_rows": E.tolist(), "adopted_ratio": ratio(E, adopted),
            "box_range": [min(box_values), max(box_values)],
            "ordered_cone_range": [min(cone_values.values()), max(cone_values.values())],
            "ordered_cone_extremes": cone_values}
    item["box_range_scenario"] = [item["box_range"][0] * scenario[0], item["box_range"][1] * scenario[1]]
    item["ordered_cone_range_scenario"] = [item["ordered_cone_range"][0] * scenario[0], item["ordered_cone_range"][1] * scenario[1]]
    for zone, q in required.items():
        for key in ("box_range", "ordered_cone_range", "box_range_scenario", "ordered_cone_range_scenario"):
            lo, hi = item[key]
            item[f"{zone}_compatible_{key}"] = bool(lo <= q <= hi)
    result["classifiers"][name] = item
grid = np.arange(1.0, 40.0001, 0.01)
result["pressure_min_wH_main_wM1"] = float(next(h for h in grid if ratio(classifiers["pressure"], np.array([h, 1.0, 1.0])) >= required["main"]))
result["composite_min_wH_all_wM1"] = float(next(h for h in grid if ratio(classifiers["composite"], np.array([h, 1.0, 1.0])) <= required["all"]))
ratios = {"operating": operating_ratio, "pressure_three_level": result["classifiers"]["pressure"]["adopted_ratio"],
          "composite_three_level": result["classifiers"]["composite"]["adopted_ratio"]}
result["exact_rmse_by_ratio"] = {z: {k: exact_rmse(r, c) for k, r in ratios.items()} for z, c in zones.items()}
station = json.loads((OUT / "station_rmse.json").read_text())
target = np.array(station["target_mm"])
boundaries = {"4-6": [3, 4, 5], "3-6": [2, 3, 4, 5], "4-7": [3, 4, 5, 6], "3-7": [2, 3, 4, 5, 6], "4-5": [3, 4], "5-6": [4, 5]}
clocks = ("operating", "pressure", "two_level", "three_level")
sensitivity = {}
for estimator in ("exact", "curvature", "shared_shape", "hard_pinn", "soft_pinn"):
    sensitivity[estimator] = {}
    for zone, columns in boundaries.items():
        values = [float(np.sqrt(np.mean((np.array(station["predictions_mm"][f"{estimator}_{c}"]) - target)[:, columns] ** 2))) for c in clocks]
        sensitivity[estimator][zone] = {"rmse_mm": values, "monotone": all(values[i] > values[i + 1] for i in range(3)),
                                        "reduction_percent": 100 * (1 - values[3] / values[0])}
result["zone_boundary_sensitivity"] = sensitivity
(OUT / "v21_classifier_compat.json").write_text(json.dumps(result, indent=1))
print("REQ", {k: round(v, 3) for k, v in required.items()})
for name, item in result["classifiers"].items():
    print(name, "adopted", round(item["adopted_ratio"], 3), "box", np.round(item["box_range"], 3), "cone", np.round(item["ordered_cone_range"], 3),
          "main/all cone", item["main_compatible_ordered_cone_range"], item["all_compatible_ordered_cone_range"])
print("exact rmse", {z: {k: round(v, 2) for k, v in d.items()} for z, d in result["exact_rmse_by_ratio"].items()})
print("minwH", result["pressure_min_wH_main_wM1"], result["composite_min_wH_all_wM1"])
