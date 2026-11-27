"""Rescore archived soft sensitivity predictions without claiming retraining."""
from __future__ import annotations

import json

import numpy as np

from .common import PACKAGE, observations, save_json, save_rows
from .revision_metrics import error_rows


def main() -> None:
    archive = json.loads((PACKAGE / "predictions/revision_soft_sensitivity.json").read_text())
    target = observations()[2]
    rows = []
    groups = {}
    for run in archive["runs"]:
        prediction = np.asarray(run["prediction_mm"])
        key = (run["forcing"], run["spatial_weight"], run["residual_weight"])
        groups.setdefault(key, []).append(prediction)
        for score in error_rows(target, prediction, "archived_soft_pinn"):
            rows.append({**score, "seed": run["seed"], "forcing": run["forcing"],
                         "spatial_weight": run["spatial_weight"],
                         "residual_weight": run["residual_weight"],
                         "fit_source": "archived_private_input_fit"})
    for (forcing, spatial, residual), predictions in groups.items():
        if len(predictions) != 5:
            raise ValueError("Five archived seeds are required per sensitivity setting")
        for score in error_rows(target, np.mean(predictions, axis=0), "archived_soft_pinn"):
            rows.append({**score, "seed": "ensemble", "forcing": forcing,
                         "spatial_weight": spatial, "residual_weight": residual,
                         "fit_source": "archived_private_input_fit"})
    save_rows("revision/archived_soft_sensitivity_scores.csv", rows)
    save_json("revision/archived_soft_sensitivity_scores.json", {
        "retrained": False, "timeline_included": False, "runs_scored": len(archive["runs"]),
        "scope": "Archived individual-seed and five-seed mean predictions scored separately",
        "rows": rows})
    print(f"ARCHIVED_SOFT_SCORING_PASS runs={len(archive['runs'])} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
