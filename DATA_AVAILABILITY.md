# Data availability

## Released in this package

| Item | Location | Source in the article |
|---|---|---|
| 90 depth readings (3 rollers, 10 stations, 3 inspections) | `data/table_A1_readings.csv` | Table A1 |
| Interval exposure aggregates by regime, event window, threshold and pressure power | `data/exposure_rows.json`, `data/revision_exposure_inputs.json` | Tables 2, 5, 8, 10, 11 and D1 |
| Undecidable hours per interval | `data/exposure_rows.json` | Table 2 |
| Inspection-design inputs and archived design results | `design/` | Tables 7, D5 and D6 |
| Archived hard-PINN seedwise fits, station predictions and soft-PINN sensitivity outputs | `predictions/` | Tables 4, D8, D10 and D11 |
| Frozen numerical references | `verification/` | Appendices C and D |
| Analysis, simulation and test code | `wear_reproduction/`, `tests/` | All computed tables |

The aggregates contain interval totals and event counts only; they do not contain a timestamped record.

## Not released

- The one-second plant operating records and the ten-minute buckets derived from them. They are proprietary third-party data held by the plant operator and remain confidential because of confidentiality and ownership restrictions. Access requires the data owner's authorization.
- The plant's dispatch schedule, equipment specification and maintenance records, which were not available to the authors.

## Release status

This package is the public release version for the GitHub repository https://github.com/Bill0538/mathematics-4668387-File-S1, whose address is given in the article's Data Availability Statement. The code is licensed under the MIT License (`LICENSE`); the readings, aggregates, archived model outputs and documentation are licensed under CC BY 4.0 (`LICENSE-DATA`). The authors have confirmed that the data owner permits the release of the readings, the aggregate interval exposures and the archived model outputs; the raw operating records remain confidential.
