# Executable analysis copies

Run `sh wear_reproduction/run_all.sh` for the original checks or `uv run --script wear_reproduction/run_revision.py` for the full revision from the package root. Modules use package-relative imports and are invoked as `python -B -m wear_reproduction.<module>` inside the pinned environment. Only `run_all.py` and `run_revision.py` support invocation by filename. Outputs are written below `results/`, never over a released archive.

## Adaptation ledger

| Original producer | Packaged implementation | Adaptation |
|---|---|---|
| revised PINN training | `rev_pinn.py`, `pinn_core.py` | Network initialization order, float64, one training thread, optimizer, schedules, losses, seeds and training budgets retained. Hard problems use interval totals instead of an operating timeline. Soft training and recorded-timeline constructor retained but excluded from the default field run. Original model outputs, including the historical K key, retained for numerical comparison. |
| shared observations and exact fitting | `common.py` | CSV reader replaces external canonical-reading import; exact constrained fit and curvature design unchanged. Output root relocated inside the package. |
| original field metrics | `metrics.py` | Only the metrics dataclass, error class and scoring function vendored. |
| revised evaluation | `rev_evaluate.py` | Original shared-shape estimator and scoring helper retained; unrelated figure/scenario orchestration omitted. |
| station errors | `station_rmse.py`, `clocks.py` | Published interval totals replace external rotation/forcing inputs. Original spatial masks, alpha and metrics unchanged. Soft predictions are explicitly loaded from the archive for rescoring only. |
| original manufactured pilot | `pilot_state.json`, `restore_pilot.py`, `pinn.py`, `protocol.json` | Original float64 state tensors stored as round-trip JSON; restore creates a checkpoint for the unchanged bound evaluator. Optional `python -m wear_reproduction.pinn pilot` retains the original 3000-update regeneration settings. Default evaluation restores the actual archived tensors, avoiding optimizer roundoff differences. |
| identifiability / forward / bound checks | same-named modules | Exposure rows and CSV replace external model inputs; obsolete freeze-file existence gate omitted. Small event-policy dependency vendored. Analytic expressions, grids, assertions and scenarios retained. Anonymization changes the event source hash, so only that provenance string is excluded from comparison; every numerical value and boolean is compared. |
| finite event policy | `event_config.py`, `event_weighting.py` | Only the event configuration and event kernel included; comments/messages translated. No equipment or connection configuration included. |
| main pressure preparation | `classifiers.py:detect/regimes/pressure_detector` | Original detection, bucket-end availability, six-bucket sums/counts, quantiles and maximum-priority persistence retained; external extraction/export code removed. Generic input supplies active pressure sums/counts. |
| alternative composite producer | `classifiers.py:composite_detector/composite_events`, `classifier_transfer.py` | Active-second weighted normalization, index formula, FIR, penalty, L2 segmentation, jump classification, calendar mapping and affine fit transfer retained. No connection or extraction code included. Default runs only synthetic detection and published-exposure metric transfer, not real classification. |
| original signal helpers | `signal_kernels.py` | Exact CPU L2 segmentation implementation; original FIR and CPU odd-padded forward/backward filter branch. GPU code and unrelated functions removed. |
| rotation, bounds and compatibility | `rotation_v5.py`, `v14_bounds.py`, `v14_compat.py`, `v21_classifier_compat.py` | Original algorithms; package data replace external paths. Optional rotation refits are not run by default. The compatibility script retains signed increments. |
| inspection design / Monte Carlo | `v23_inspection_design.py`, `v25_design_montecarlo.py` | Original calculations with package input/output roots and dependency metadata; archived numerical design results remain in `design/`. |

The hard runner receives only Inspections 1 and 2. Inspection 3 is loaded separately by scoring/check modules; it is never used in hard training or model selection. No cached prediction is substituted for a trained hard prediction. The extra aggregate scalars in `data/exposure_rows.json:hard_fit_floating_point_reductions` preserve the original normalized-coordinate accumulation order, which is not recoverable bit for bit from separately summed H/M/L rows. `exposure_reductions.py` contains the exact original reduction sequence and is optional custodian-side code, not a default external input. Protocol metadata preserve historical settings, including older spatial alpha=1 references; **Table 3 uses matched alpha=0.01*60/24**, following its actual station-metric producer.

## Generic detector input

Generate and classify a fixture inside the pinned environment:

```sh
python -B -m wear_reproduction.synthetic_fixture results/synthetic_buckets.json
python -B -m wear_reproduction.classifiers results/synthetic_buckets.json results/synthetic_classifiers.json
python -B -m wear_reproduction.test_classifiers
```

The JSON schema is `BucketInput` in `classifiers.py`: `synthetic`, `calibration_end_day`, `end_day`, and `buckets`. Each row has:

| Field | Meaning |
|---|---|
| `day` | Bucket-start day from an anonymous origin; rows form a regular 600-second calendar grid. Include shutdown rows explicitly. |
| `active_seconds` | Seconds with `motor_running == 1` and finite `feed_rate > 1` in that bucket, in [0,600]. The generic input is already bucketed; it does not infer this count from a bucket mean. |
| `pressure_count`, `pressure_sum` | Count and sum of finite nonnegative active journal-pressure samples. Counts must equal active seconds; missing active pressure is rejected, not silently interpolated. |
| `journal_pressure`, `hydraulic_pressure`, `feed_rate`, `bowl_dp`, `classifier_speed`, `classifier_speed_setpoint` | Six active-only bucket means for the composite classifier. Inactive rows may contain null; active rows must have all six finite. |

The main detector normalizes pressure by its active-second weighted calibration mean. Its score needs at least 300 active seconds in the trailing six calendar buckets and a currently active bucket. Invalid scores reset the previous category. Equality crosses thresholds via right-sided search. Events are available at the completed bucket's end (index i+1), never its start. The fixture includes a 30-hour shutdown; persistence continues to expire on calendar time during that gap, with zero active exposure.

The composite classifier compresses to active buckets before filtering and segmentation, as in the original. It normalizes six signals by calibration active-second weighted means, forms `((journal_pressure+hydraulic_pressure)/2)*feed_rate*bowl_dp*((classifier_speed+classifier_speed_setpoint)/2)`, then standardizes by its calibration weighted mean and population standard deviation. Its FIR is exactly `firwin(2, .05, window="hamming")`, followed by `filtfilt(..., padtype="odd")`. The penalty is `2*sigma2*ln(N)`, with `sigma2=mean(diff(filtered)**2)/2`, and segmentation uses `min_size=30`. Upward jumps compare truncated windows of up to 50 active buckets; H is >=1.5, M >=0.7, otherwise L. Its offline event time is the start of the first bucket of the right segment (no extra one-bucket delay). Because it filters both directions and reads right-side windows, it is **not a causal online detector**. Both detectors use 24-calendar-hour maximum-priority persistence, H over M over L; overlapping events never multiply.

The fixture tests also exercise the soft neural integral/residual/backpropagation using the original four-segment manufactured forcing. This is an execution smoke test without field training or a new numerical experiment.

## Confidential soft input contract

An authorized custodian can call `confidential_problem(path, clock)` and then the original `train(problem, seed, False, weight=1., updates=20000)`. The neutral NPZ must contain `day`, `dt_hours`, `pressure_ratio`, and integer `regime` (H/M/L = 0/1/2), on the original anonymous bucket grid. Preserve the original zero-duration buckets and ordering. The standard `job` function intentionally rejects soft requests without this explicit input. The original rule-defined 40000-update fallback must also be applied if the collapse rule fails; its implementation remains in `job`, but the caller must use the confidential problem rather than the hard-only interval representation. No such input is bundled.
