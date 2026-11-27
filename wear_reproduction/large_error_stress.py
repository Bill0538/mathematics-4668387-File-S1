"""Large reading-error stress test on the Table D6 cell (Round 2 revision).

Same cell as Table D6 (adopted weights, nine main-zone positions, 1000 pressure-normalized
hours of added budget, nominal and pure-M designs), same noise fields (seed 20261014, drawn
once and scaled by the amplitude), same estimators, domains, success rule and failure
handling. Amplitudes 0.5 and 1 mm reproduce the archived cells; 2 and 3 mm are added.
This is a stress test of the estimators, not an estimate of the field error distribution.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .design_recovery import designs, geometry, noise_fields
from .exposure_sensitivity import write_csv
from .weight_recovery import (ADOPTED, OUTPUT, clean_depths, compare, inputs, metadata,
                              paired_summary, quantile_intervals, summarize)

AMPLITUDES = (0.5, 1.0, 2.0, 3.0)
DESIGNS = ("nominal", "pure_M")


def run(replicates: int = 20000, output: Path = OUTPUT) -> dict:
    started = time.perf_counter()
    e, base, increment, zones = inputs()
    mask = zones["main"]
    fields = noise_fields(replicates)
    plans = designs(e)
    results = []
    for scenario, field in fields.items():
        for epsilon in AMPLITUDES:
            noise = epsilon * field[:, mask.ravel()]
            for name in DESIGNS:
                rows = np.vstack([e, 1000 * plans[name]])
                clean = clean_depths(rows, ADOPTED, base[mask], increment[mask])
                fits = compare(clean + noise, rows)
                results.append({"noise": scenario, "epsilon_mm": epsilon,
                                "marginal_rms_mm": epsilon / np.sqrt(3), "design": name,
                                "shares": plans[name].tolist(), **geometry(rows, ADOPTED),
                                "estimators": {k: {**summarize(v, ADOPTED, k.endswith("_ordered")),
                                                   **quantile_intervals(v, ADOPTED)}
                                               for k, v in fits.items()},
                                "paired_estimators": paired_summary(fits, ADOPTED)})
            print(f"LARGE_ERROR_PROGRESS noise={scenario} epsilon={epsilon}", flush=True)
    payload = {**metadata(replicates), "cell": {"weights": "adopted", "zone": "main (9)",
               "budget_pressure_normalized_hours": 1000.0, "designs": list(DESIGNS),
               "amplitudes_mm": list(AMPLITUDES)},
               "noise_protocol": "design_recovery.noise_fields, scaled by epsilon; identical fields across designs and amplitudes",
               "runtime_seconds": time.perf_counter() - started, "results": results}
    output.mkdir(parents=True, exist_ok=True)
    (output / "large_error_stress.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_csv(output / "large_error_sensitivity_results.csv",
              [{"noise": r["noise"], "epsilon_mm": r["epsilon_mm"], "marginal_rms_mm": r["marginal_rms_mm"],
                "design": r["design"], "sigma_min": r["sigma_min"], "estimator": name,
                **{k: v for k, v in summary.items() if not isinstance(v, list)},
                "joint_median_mc95": summary["joint_median_mc95"], "joint_p90_mc95": summary["joint_p90_mc95"]}
               for r in results for name, summary in r["estimators"].items()])
    print(f"LARGE_ERROR_COMPLETE cases={len(results)} replicates={replicates} "
          f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.replicates, args.output)
