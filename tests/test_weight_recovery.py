"""Protocol, original-estimator, shared-error, and summary regression tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from wear_reproduction.depth_estimation import pooled_ratio
from wear_reproduction.design_recovery import designs, geometry, noise_fields
from wear_reproduction.weight_recovery import (
    ADOPTED,
    NOMINAL,
    SEED,
    clean_depths,
    compare,
    inputs,
    paired_summary,
    summarize,
)


class RecoveryProtocolTests(unittest.TestCase):
    def setUp(self):
        self.e, self.base, self.increment, self.zones = inputs()
        self.rows = np.vstack([self.e, 1000 * NOMINAL])
        mask = self.zones["main"]
        self.clean = clean_depths(self.rows, ADOPTED, self.base[mask], self.increment[mask])

    def test_released_observations_and_masks_preserve_baseline(self):
        self.assertEqual(self.base.shape, (3, 10))
        self.assertEqual(self.zones["main"].sum(), 9)
        self.assertEqual(self.zones["positive"].sum(), 25)
        assert_allclose(np.diff(self.clean, axis=-1)[:, 0], self.increment[self.zones["main"]])

    def test_original_loop_and_batched_ratio_are_identical(self):
        rng_loop, rng_batch = np.random.default_rng(SEED), np.random.default_rng(SEED)
        for epsilon in (0., .25, .5, 1.):
            n = 1 if epsilon == 0 else 31
            reference = []
            for _ in range(n):
                d = np.diff(self.clean + rng_loop.uniform(-epsilon, epsilon, self.clean.shape), axis=1)
                q = (d[:, :1] * d[:, 1:]).sum(axis=0) / (d[:, 0] ** 2).sum()
                b = self.rows[1:, :2] - q[:, None] * self.rows[0, :2]
                beta = q * self.rows[0, 2] - self.rows[1:, 2]
                reference.append(np.linalg.solve(b, beta))
            y = self.clean + rng_batch.uniform(-epsilon, epsilon, (n, *self.clean.shape))
            assert_allclose(pooled_ratio(y, self.rows)["weights"], reference, atol=2e-12)

    def test_constrained_ratio_minimizes_relation_loss_without_clipping(self):
        rng = np.random.default_rng(33)
        for _ in range(10):
            y = self.clean + rng.uniform(-2, 2, self.clean.shape)
            d = np.diff(y, axis=1)
            q = (d[:, :1] * d[:, 1:]).sum(0) / (d[:, 0] ** 2).sum()
            b, beta = self.rows[1:, :2] - q[:, None] * self.rows[0, :2], q * self.rows[0, 2] - self.rows[1:, 2]
            objective = lambda w, b=b, beta=beta: np.sum((b @ w - beta) ** 2) / 1e6
            reference = minimize(objective, [2., 1.5], method="SLSQP", bounds=((1, 3), (1, 3)),
                                 constraints=[{"type": "ineq", "fun": lambda w: w[0] - w[1]}],
                                 options={"ftol": 1e-12, "maxiter": 500})
            self.assertTrue(reference.success)
            fast = pooled_ratio(y, self.rows, True)["weights"][0]
            self.assertAlmostEqual(objective(fast), reference.fun, places=9)

    def test_four_depth_errors_induce_negative_adjacent_increment_covariance(self):
        errors = noise_fields(60000)["independent"]
        delta = np.diff(errors[:, 0], axis=1)
        covariance = np.cov(delta, rowvar=False)
        assert_allclose(np.diag(covariance), [2/3] * 3, atol=.012)
        self.assertAlmostEqual(covariance[0, 1], -1/3, delta=.012)
        self.assertAlmostEqual(covariance[1, 2], -1/3, delta=.012)
        self.assertAlmostEqual(covariance[0, 2], 0, delta=.012)

    def test_noise_has_matched_rms_and_declared_shared_covariance(self):
        fields = noise_fields(50000)
        for name, values in fields.items():
            self.assertAlmostEqual(np.mean(values ** 2), 1/3, delta=.004)
            covariance = np.cov(values[:, 0, 0], values[:, 1, 0])[0, 1]
            self.assertAlmostEqual(covariance, 0 if name == "independent" else 1/6, delta=.007)
        cross = np.cov(fields["roller_inspection_shared"][:, 0, 0],
                       fields["roller_inspection_shared"][:, 10, 0])[0, 1]
        self.assertAlmostEqual(cross, 0, delta=.007)
        assert_allclose(noise_fields(2)["independent"], noise_fields(2)["independent"], atol=0)

    def test_fixed_budget_and_historical_nonidentifiability(self):
        for name, mix in designs(self.e).items():
            self.assertAlmostEqual(mix.sum(), 1)
            rows = np.vstack([self.e, 1000 * mix])
            info = geometry(rows, ADOPTED)
            self.assertEqual(info["identifiable"], not name.startswith("historical"))
            if name.startswith("historical"):
                fits = compare(self.clean, rows)
                self.assertTrue(all(v["failed"].all() for v in fits.values()))

    def test_failures_not_discarded_from_success_or_quantiles(self):
        fit = {"weights": np.array([[2., 1.], [np.nan, np.nan]]),
               "failed": np.array([False, True]), "boundary": np.array([False, False]),
               "reason": "test_failure"}
        result = summarize(fit, [2., 1., 1.], False)
        self.assertEqual(result["finite_estimates"], 1)
        self.assertEqual(result["failure_rate"], .5)
        self.assertEqual(result["success_le_0_25"], .5)
        self.assertIsNone(result["joint_p90"])
        self.assertTrue(result["joint_p90_is_infinite"])
        self.assertIsNone(result["boundary_hit_rate"])
        self.assertIsNone(summarize(fit, [2., 1., 1.], True)["domain_violation_rate"])

    def test_estimators_share_depths_and_pairing_reports_zero_at_zero_noise(self):
        fits = compare(self.clean, self.rows)
        for stats in paired_summary(fits, ADOPTED).values():
            self.assertEqual(stats["depth_minus_ratio_success"], 0)
        with self.assertRaises(ValueError):
            noise_fields(0)
        with self.assertRaises(ValueError):
            clean_depths(self.rows, ADOPTED, np.ones(2), np.array([-1., 1.]))


if __name__ == "__main__":
    unittest.main()
