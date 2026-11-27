# File S1: wear-model reproduction code (public release version)

This version is the public release of File S1 for the GitHub repository https://github.com/Bill0538/mathematics-4668387-File-S1, whose address is given in the article's Data Availability Statement. The code (`wear_reproduction/`, `tests/`) is licensed under the MIT License (`LICENSE`); the data, archived model outputs and documentation are licensed under CC BY 4.0 (`LICENSE-DATA`). `REPRODUCIBILITY.md` lists what can be recomputed from this package, and `DATA_AVAILABILITY.md` lists what is released and what remains confidential.

**Submission author metadata:** kim kyeongryong

This package contains the inspection readings, aggregate exposure inputs, numerical code and tests accompanying the first and second revisions. It does not contain the plant's timestamped operating records.

The three roll tires are separate physical components. They share the recorded operating history; neither the 30 positions nor the 90 depth readings are treated as independent machine histories.

If an inspection finds any measured location near the wear limit, all three tires are removed for factory build-up welding to as-new condition. For the three-inspection cycle reported here, however, repairs were deliberately withheld to examine the wear-life curve. Negative measured increments are retained; they are not evidence of welding during this cycle, and their cause has not been established.

## Run

Install `uv`, unzip the package and run:

```sh
uv run --script wear_reproduction/run_revision.py
```

The launcher selects Python 3.12 and installs the pinned scientific dependencies. It runs the original reproduction, the revision analyses, the timing comparison and the tests. Outputs are written only to `results/`. The Monte Carlo studies and neural fits take longer than the deterministic table calculations.

The archived nonlinear shared-shape fit used the BLAS default thread configuration. The launcher reproduces that stage with the three BLAS/OpenMP thread overrides unset, then runs the new analyses and benchmark with one thread per fit. Changing the archived optimizer's BLAS thread setting produced a 1.51e-6-mm prediction difference on the verification host; its strict numerical comparison is retained.

The Monte Carlo producers retain their per-replicate arrays, currently about 0.7 GB in total. These regenerated intermediate arrays are excluded from the submission archive.

To limit concurrent fits:

```sh
uv run --script wear_reproduction/run_revision.py --workers 4
```

For the original tables and manufactured tests only:

```sh
uv run --script wear_reproduction/run_all.py
```

Use the package directory as the working directory when invoking individual modules with an existing compatible Python environment. The original directory name `code` was replaced with `wear_reproduction` to avoid shadowing Python's standard-library module.

## Inputs

- `data/table_A1_readings.csv`: the 90 readings in Appendix A, with relative inspection day, roller, station and depth.
- `data/exposure_rows.json`: original interval exposures and full-precision reductions.
- `data/revision_exposure_inputs.json`: aggregate scenarios for the duration, threshold, ordered-weight and pressure-power comparisons. Each row contains interval totals and event counts, not a bucket history.
- `predictions/`: archived hard-PINN seed fits and original predictions used for metric checks.
- `design/`: inspection-design inputs and original reference statistics.
- `verification/`: frozen numerical references and coverage documentation.

The original 6/24/72-hour exposure rows, and pressure powers zero and one, are checked against the previously reported duration, operating-time and pressure baselines. Fixed sensitivity settings are not selected using Inspection 3.

## Analyses

| Module | Calculation |
|---|---|
| `reproduce` | Original exact-fit, regression, hard-PINN, detector, design and manufactured checks |
| `exposure_sensitivity` | Released aggregate exposure scenarios and position/roller/seed metrics |
| `restoration_sensitivity` | Net/gross restoration scenarios and stable-coefficient compatibility |
| `margin_life` | Conditional net continuation, assumed gross wear and explicit repair paths |
| `weight_recovery` | Pooled-ratio and direct-depth estimators on the same noisy readings |
| `design_recovery` | Fixed-budget inspection designs under independent and correlated reading errors |
| `pinn_sensitivity` | Spatial-penalty fits and, with custodian input, soft residual-penalty fits |
| `depth_sensitivity` | Beta and penalty-coordinate comparisons |
| `pinn_benchmark` | Separate fit/prediction times, parameter counts and optimizer budgets |
| `compare_revision` | Numerical comparison with frozen revision references |
| `shutdown_sensitivity` | Hypothetical shutdown-misclassification scenarios S1–S5 (Table D12) |
| `large_error_stress` | Table D6 cell repeated at 2 and 3 mm reading-error amplitudes (Table D13) |
| `max_wear_sensitivity` | Roller-maximum errors across Table 4, seeds, durations, thresholds, pressure powers, ordered weights, the alternative classifier and undecidable hours (Tables 8 and D1) |
| `max_wear` | Roller-maximum metric definitions used by the three modules above |

Run `pinn_benchmark` without other compute-intensive jobs. Its wall times describe the machine and environment recorded in the output; they are not cross-platform performance guarantees.

## Confidential-input boundary

The public package regenerates interval-based models, inspection simulations, restoration scenarios and downstream comparisons from released aggregates. It cannot reconstruct the real event timeline from those aggregates. Original soft-PINN predictions can be rescored, but their time-resolved training cannot be independently repeated without the operating input.

`predictions/revision_soft_sensitivity.json` also releases the 120 completed soft sensitivity fit outputs without their operating timeline. Rescore individual predictions with:

```sh
python -B -m wear_reproduction.soft_sensitivity_scores
```

The resulting files explicitly mark these fits as archived, not retrained. Five-seed mean-prediction errors differ from the mean of individual-seed errors.

A data custodian can supply the neutral forcing-array input explicitly:

```sh
uv run --script wear_reproduction/run_revision.py \
  --private-forcing /path/to/forcing_24.npz
```

The required arrays and the private/public distinction are documented in `verification/coverage.md`. Do not substitute a manufactured timeline for the confidential input and describe it as a reproduction of the field run.

The custodian-side exposure export is separate:

```sh
python -m wear_reproduction.exposure_sensitivity /path/to/forcing_24.npz
```

It writes aggregate scenario inputs under `results/revision/`. The released JSON is a fixed copy of that export.

## Interpretation

The wear depth at an inspection is an observed reading. The 70 mm design wear limit is the modeled first-crossing threshold; 60 mm remains an auxiliary sensitivity threshold. Under the field maintenance practice, if any monitored position is found near 70 mm at inspection, all three roll tires are removed and restored to as-new condition by off-site build-up welding. No numerical proximity tolerance is assumed. The calculated 70 mm crossing is not an observed crossing time or an instruction to operate up to that point.

According to the equipment designer's criterion, new roll tires have a warranty period of 20,000 actual operating hours, and tires are replaced with new ones after 20,000 h of use. The original document was not available, and contract terms were not independently verified; no warranty coverage or reset is inferred for weld-restored tires. The figure is not a measured wear life, a safety guarantee or a 20,000 EOH limit. The hypothetical future-repair paths are followed for this 20,000 h replacement period, counted from Inspection 3, which makes the horizon an upper bound on the remaining service. Any EOH conversion of the warranty reference is a conditional exposure comparison, not a warranty in EOH.

The margin-life summary uses first crossing over all 30 positions. Its 13,560 summary-group rows are part of 54,240 outputs that also include the three individual-roller groups. The minimum and maximum use finite crossing times; absence of crossing under zero rate differs from no crossing within a finite repair-path horizon.

Restoration amounts, reading errors and future operating mixes are sensitivity assumptions. The restoration-correction studies are counterfactual analyses, not reconstructions of repairs in the observed cycle. Restoration does not change operating exposure totals. The archived name `historical_net_rate_continuation` denotes continuation of the rate fitted to observed increments; in this no-repair cycle it does not incorporate actual weld restoration. Adding assumed past restoration changes that rate only within a counterfactual scenario.

Frozen references retain the original numerical outputs. The margin-life reference's assumptions text matches the current producer and uses the clarified no-repair observation history. No measured depths, exposure totals, fitted predictions, scenario settings or numerical results were altered.

Weight recovery is a manufactured study under stated stable-rate and corrected-depth assumptions. Ordered-domain violations for unrestricted estimates differ from boundary hits in constrained fits. Better matrix conditioning need not imply lower estimation error for every noise model or estimator.

The retrospective main-zone results and the use of realized evaluation-interval operating inputs remain conditional case-study evidence. No script selects a favorable threshold, event weight, pressure exponent, beta or regularization coefficient using the final inspection.

The calendar clock is retained only for the original diagnostic table. It accumulates exposure through confirmed shutdowns and is excluded from the substantive restoration comparisons.

## Second-revision analyses

`shutdown_sensitivity`, `large_error_stress` and `max_wear_sensitivity` use only the released readings, aggregate exposures, archived fits and the seeded noise fields; they need no confidential input. The unrecorded periods are dispatch-scheduled shutdowns of the mill; the shutdown scenarios add hypothetical operating hours to test sensitivity and do not change that record. The large-error runs are stress tests of the estimators, not estimates of the field reading-error distribution. Their outputs are written to `results/revision/` as `shutdown_sensitivity_results.csv`, `large_error_sensitivity_results.csv` and `max_wear_sensitivity_results.csv`; reference copies of the outputs used in the article are in `verification/round2/`. `tests/test_round2_sensitivity.py` checks the metric definitions, the shutdown caps and the reproduction of Tables 4 and D6.
