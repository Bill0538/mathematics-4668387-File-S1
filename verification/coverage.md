# Reproduction coverage

The package distinguishes generated field-exposure aggregates, archived field predictions and fully regenerable manufactured experiments.

## Public inputs

The 90 depth readings and original exposure rows are printed in the manuscript and also provided in machine-readable form. The revision exposure JSON adds only interval sums, event counts and fixed sensitivity settings. It contains no bucket-level sequence, absolute plant timestamps, sensor identifiers or database connection information.

These inputs support:

- the original exact-integration, curvature-regression and shared-shape calculations;
- hard-constrained PINN fitting, whose temporal dependence reduces to interval exposure;
- station, roller and seed error reaggregation;
- replay of the exported duration, threshold, weight and pressure-power comparisons;
- illustrative restoration and conditional margin-life scenarios;
- original and new weight-estimator and inspection-design simulations;
- hard-PINN spatial-penalty and depth-dependent comparisons;
- fit/prediction cost comparisons in the recorded execution environment.

## Archived predictions

The original hard-PINN seed predictions and station predictions are included for independent numerical comparison. Original soft-PINN errors can be recalculated from archived predictions. That rescoring does not repeat time-resolved soft-PINN training.

## Custodian input

The optional `--private-forcing` input is a NumPy NPZ file with one common ten-minute calendar grid:

| Array | Meaning |
|---|---|
| `day` | Relative day from Inspection 1 |
| `dt_hours` | Recorded active duration in each bucket |
| `pressure_ratio` | Nonnegative normalized active pressure |
| `pressure_exposure` | Duration-weighted pressure contribution |
| `regime` | Adopted event-regime assignment |
| `score` | Main detector score, including its missing-value mask |
| `primary` | Evaluation clock mask used by the original producer |
| `train` | First-interval mask used by the original producer |

The original custodian file also records exposure-bound and recording masks. Soft-PINN residual evaluation and a new field-event detection export require the real bucket input. Published interval aggregates cannot determine that sequence, and the package does not attempt to manufacture one.

## Interpretation and exclusions

The field case is a retrospective conditional reconstruction using realized operating inputs. The main zone was selected after the final inspection had been examined. The package does not turn it into prospective validation by fixing settings before a later rerun.

The three-inspection measurement cycle was conducted without repair, whereas the reported maintenance trigger is a reading near the wear limit, followed by factory restoration of all three tires together. Restoration and error sensitivities are counterfactual scenarios, not observations of actual weld amounts or a measured metrology distribution. Continuation of the observed-increment rate, counterfactually adjusted gross-rate paths and hypothetical future repair paths are separate calculations. The 70 mm first crossing is a modeled wear endpoint, not an observed crossing or an operating instruction. The authors report a designer-stated 20,000 actual operating-hour warranty for new tires only; the package neither verifies contract terms nor extends them to restored tires. The EOH comparison and the hypothetical repair simulation's numerical stopping horizon are not warranty terms.

The inspection simulations use synthetic corrected depths with stated stable-rate assumptions. Rank-deficient designs, domain violations, constrained boundary hits and numerical failures remain in the recorded results rather than being silently dropped.

Both estimators use full exposure rank as the same point-estimation eligibility rule, including when the weight box is imposed. Rank-deficient rows therefore record no point estimate. This is a generic interior criterion, not a claim that inequality constraints can never create exceptional uniqueness at a boundary. Such prior-boundary identification is not assessed by the simulations.

Wall-time values vary with host load and hardware. They are not included in numeric equality checks against frozen statistical references.
