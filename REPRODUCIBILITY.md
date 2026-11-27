# Reproducibility of the published results

This guide states which results in the article can be regenerated from this package and how. Run every command from the package root.

## Environment

- Python 3.12 with numpy 2.1.3, scipy 1.15.3 and pydantic 2.10.3; the neural fits additionally use torch 2.9.1 (CPU) and the tests pytest 8.3.5. `wear_reproduction/run_revision.py` declares these pins as inline `uv` script metadata.
- Full run: `uv run --script wear_reproduction/run_revision.py --workers 8` runs the original reproduction, the first- and second-revision analyses, the timing benchmark, the frozen-reference comparison and the tests. Outputs go to `results/`.
- Single module: `uv run --no-project --python 3.12 --with numpy==2.1.3 --with scipy==1.15.3 --with pydantic==2.10.3 python -B -m wear_reproduction.<module>`.
- Seeds: the Monte Carlo studies use seed 20261014; the neural fits use seeds 11, 23, 37, 51 and 71.
- Threads: the launcher runs the archived shared-shape stage with the default BLAS thread setting and all other stages with one thread per fit (see `README.md`). Wall-clock times in the benchmark describe the recorded host only.

## Level 1: recomputed from released data

These results are recomputed from `data/`, `design/` and the seeded random streams:

- structural identifiability and rank checks, manufactured problems and bound checks (`reproduce`, `bound_checks`, `identifiability`);
- classifier–weight compatibility from the released exposure rows (`v21_classifier_compat`, `exposure_sensitivity`);
- inspection design, conditioning certificates and the weight-recovery and design Monte Carlo studies (`v23_inspection_design`, `weight_recovery`, `design_recovery`, Tables 7, D5 and D6);
- station-wise exact integration, curvature-penalized regression and the shared-shape estimator, and all exposure-ratio scenarios (Tables 4, 8 and D1 for these estimators);
- restoration compatibility, counterfactual forward scenarios and margin-life scenarios (`restoration_sensitivity`, `margin_life`, Tables D2 to D4);
- hard-constrained PINN fits, spatial-penalty fits, depth-dependent fits and the timing benchmark (`pinn_sensitivity`, `depth_sensitivity`, `pinn_benchmark`; Tables D7, D9 and D10 and the hard-PINN rows of Table D8), which use only the 90 readings and interval exposures;
- second-revision analyses: shutdown misclassification (`shutdown_sensitivity`, Table D12), large reading errors (`large_error_stress`, Table D13) and roller-maximum errors (`max_wear_sensitivity`, Tables 8 and D1).

## Level 2: rescored from archived outputs

`predictions/` holds the archived seedwise hard-PINN fits, the original station predictions and the 120 completed soft-PINN sensitivity fits. Their errors, including the roller-maximum errors, are recomputed from these files (`soft_sensitivity_scores`, `max_wear_sensitivity`). The soft-PINN fits are rescored, not retrained.

## Level 3: requires the confidential operating record

These steps need the timestamped one-second or ten-minute operating record, which is not released:

- extraction of operating states and event regimes from the record (Table 2 quantities, event counts and the aggregate exposure rows themselves);
- time-resolved soft-PINN training and its residual checks;
- the alternative composite classifier's change-point segmentation.

A data custodian can supply the forcing array described in `verification/coverage.md` with `--private-forcing`; a manufactured timeline must not be described as a reproduction of the field run.

## Verification

- `compare_revision` compares regenerated outputs with the frozen references in `verification/`.
- `tests/` contains 71 tests, including `tests/test_round2_sensitivity.py`, which checks the roller-maximum definitions, the hypothetical-hour caps and the reproduction of Tables 4 and D6.
- `verification/round2/` holds reference copies of the second-revision result tables used in the article.
