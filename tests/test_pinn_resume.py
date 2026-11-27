"""Resume accepts only matching, finite, full-budget completed checkpoints."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wear_reproduction import pinn_sensitivity


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        results = patch.object(pinn_sensitivity, "RESULTS", Path(directory.name))
        results.start()
        self.addCleanup(results.stop)

    def record(self, hard=True):
        spec = ("operating", 11, hard, .01, 1., None if hard else "runtime-private-input")
        matrix = [[float(10*r+j) for j in range(10)] for r in range(3)]
        record = {"forcing": "operating", "seed": 11, "variant": "hard" if hard else "soft",
                  "spatial_weight": .01, "residual_weight": 1., "status": "completed",
                  "updates": 5000 if hard else 20000, "coefficient_warm_updates": 1500,
                  "rate_warm_updates": 0 if hard else 1500,
                  "b_mm": [row[:] for row in matrix], "d_mm": [row[:] for row in matrix],
                  "prediction_mm": matrix}
        return spec, record

    def checkpoint(self, spec, record):
        path = pinn_sensitivity.result_path(spec)
        path.write_text(json.dumps(record))
        return path

    def test_missing_checkpoint_is_queued(self):
        spec, _ = self.record()
        runs, pending = pinn_sensitivity.resume_runs([spec])
        self.assertEqual(runs, [])
        self.assertEqual(pending, [spec])

    def test_completed_full_budget_records_are_reused(self):
        for hard in (True, False):
            with self.subTest(hard=hard):
                spec, record = self.record(hard)
                path = self.checkpoint(spec, record)
                original = path.read_bytes()
                runs, pending = pinn_sensitivity.resume_runs([spec])
                self.assertEqual(runs, [record])
                self.assertEqual(pending, [])
                self.assertEqual(path.read_bytes(), original)

    def test_wrong_budget_is_rejected(self):
        for hard in (True, False):
            for field in ("updates", "coefficient_warm_updates", "rate_warm_updates"):
                with self.subTest(hard=hard, field=field):
                    spec, record = self.record(hard)
                    record[field] += 1
                    self.checkpoint(spec, record)
                    with self.assertRaisesRegex(ValueError, "Checkpoint contract mismatch"):
                        pinn_sensitivity.resume_runs([spec])

    def test_wrong_identity_or_incomplete_status_is_rejected(self):
        changes = {"forcing": "pressure", "seed": 23, "variant": "soft",
                   "spatial_weight": .1, "residual_weight": 10., "status": "failed"}
        for field, value in changes.items():
            with self.subTest(field=field):
                spec, record = self.record()
                record[field] = value
                self.checkpoint(spec, record)
                with self.assertRaisesRegex(ValueError, "Checkpoint contract mismatch"):
                    pinn_sensitivity.resume_runs([spec])

    def test_malformed_prediction_shape_is_rejected(self):
        for prediction in (None, [], [1.]*30, [[1.]*9]*3, [[1.]*10]*2):
            with self.subTest(prediction=prediction):
                spec, record = self.record()
                record["prediction_mm"] = prediction
                self.checkpoint(spec, record)
                with self.assertRaisesRegex(ValueError, "Invalid checkpoint prediction_mm"):
                    pinn_sensitivity.resume_runs([spec])

    def test_nonfinite_prediction_is_rejected(self):
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid):
                spec, record = self.record()
                record["prediction_mm"][1][4] = invalid
                self.checkpoint(spec, record)
                with self.assertRaisesRegex(ValueError, "Invalid checkpoint prediction_mm"):
                    pinn_sensitivity.resume_runs([spec])


if __name__ == "__main__":
    unittest.main()
