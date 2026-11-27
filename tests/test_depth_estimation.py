"""Behavior and independent optimization checks for profiled depth estimation."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import least_squares, minimize

from wear_reproduction.depth_estimation import (
    VERTICES,
    boundary,
    depth_loss,
    direct_depth,
    in_domain,
    pooled_ratio,
)
from wear_reproduction.weight_recovery import ADOPTED, NOMINAL, clean_depths, inputs


class DepthEstimationTests(unittest.TestCase):
    def setUp(self):
        e, base, increment, zones = inputs()
        self.rows = np.vstack([e, 1000 * NOMINAL])
        self.clean = clean_depths(self.rows, ADOPTED, base[zones["main"]], increment[zones["main"]])

    def test_zero_noise_recovers_interior_and_vertices(self):
        for truth in (ADOPTED, *[np.r_[v, 1] for v in VERTICES]):
            y = self.clean[:, :1] + (self.clean - self.clean[:, :1]) * 0
            rates = np.arange(1, 10) / 1000
            y = y + np.outer(rates, np.r_[0., np.cumsum(self.rows @ truth)])
            for estimator in (direct_depth, pooled_ratio):
                for ordered in (False, True):
                    fit = estimator(y, self.rows, ordered)
                    self.assertFalse(fit["failed"].any())
                    assert_allclose(fit["weights"][0], truth[:2], atol=2e-10)

    def test_unrestricted_global_fit_matches_joint_nuisance_reference(self):
        rng = np.random.default_rng(12)
        for epsilon in (.25, 1., 3.):
            y = self.clean + rng.uniform(-epsilon, epsilon, self.clean.shape)
            fast = direct_depth(y, self.rows)["weights"][0]
            x = np.vstack([np.zeros(3), np.cumsum(self.rows, axis=0)])
            n = len(y)

            def residual(theta, *, n=n, x=x, y=y):
                w = np.r_[theta[:2], 1.]
                return (theta[2:2+n, None] + theta[2+n:, None] * (x @ w) - y).ravel()

            references = []
            for start in ((2., 1.5), (1., 1.), (3., 2.)):
                initial = np.r_[start, y[:, 0], np.full(n, .003)]
                fit = least_squares(residual, initial, x_scale="jac", max_nfev=2000,
                                    ftol=1e-12, xtol=1e-12, gtol=1e-10)
                self.assertTrue(fit.success)
                references.append(fit)
            best = min(references, key=lambda fit: np.sum(fit.fun ** 2))
            assert_allclose(fast, best.x[:2], atol=2e-5, rtol=1e-5)
            self.assertAlmostEqual(depth_loss(y, self.rows, fast), np.sum(best.fun ** 2), places=8)

    def test_ordered_global_fit_matches_slow_multistart_reference(self):
        rng = np.random.default_rng(30)
        for epsilon in (.5, 2., 10.):
            for _ in range(4):
                y = self.clean + rng.uniform(-epsilon, epsilon, self.clean.shape)
                fast = direct_depth(y, self.rows, True)
                self.assertFalse(fast["failed"].any())
                self.assertTrue(in_domain(fast["weights"]).all())
                references = []
                for initial in ((2., 1.5), *VERTICES):
                    fit = minimize(lambda w, y=y: depth_loss(y, self.rows, w), initial,
                                   method="SLSQP", bounds=((1, 3), (1, 3)),
                                   constraints=[{"type": "ineq", "fun": lambda w: w[0] - w[1]}],
                                   options={"maxiter": 500, "ftol": 1e-10})
                    if fit.success:
                        references.append(fit.fun)
                self.assertTrue(references)
                self.assertAlmostEqual(depth_loss(y, self.rows, fast["weights"][0]), min(references), places=6)

    def test_offsets_per_station_cancel_but_inspection_offsets_do_not(self):
        rng = np.random.default_rng(1)
        y = self.clean + rng.uniform(-.5, .5, self.clean.shape)
        for estimator in (direct_depth, pooled_ratio):
            for ordered in (False, True):
                original = estimator(y, self.rows, ordered)["weights"]
                shifted = estimator(y + np.arange(9)[:, None] * 8 - 100, self.rows, ordered)["weights"]
                assert_allclose(original, shifted, atol=1e-10)
                inspection_shift = estimator(y + np.array([0., 1., -.5, .5]), self.rows, ordered)["weights"]
                self.assertGreater(np.linalg.norm(original - inspection_shift), .01)

    def test_rank_deficient_exposure_never_returns_arbitrary_weights(self):
        rows = self.rows.copy()
        rows[2] = rows[0] / rows[0].sum() * 1000
        for estimator in (direct_depth, pooled_ratio):
            for ordered in (False, True):
                fit = estimator(self.clean, rows, ordered)
                self.assertTrue(fit["failed"].all())
                self.assertTrue(np.isnan(fit["weights"]).all())
                self.assertEqual(fit["reason"], "rank_deficient_exposure")

    def test_unconstrained_is_retained_and_ordered_fit_has_boundary(self):
        truth = np.array([4., .5, 1.])
        y = 10 + np.outer(np.arange(1, 10) / 1000, np.r_[0., np.cumsum(self.rows @ truth)])
        for estimator in (direct_depth, pooled_ratio):
            free = estimator(y, self.rows)
            ordered = estimator(y, self.rows, True)
            assert_allclose(free["weights"][0], truth[:2], atol=1e-9)
            self.assertFalse(in_domain(free["weights"])[0])
            self.assertFalse(free["boundary"].any())
            self.assertTrue(boundary(ordered["weights"]).all())

    def test_no_signal_and_invalid_inputs_are_explicit(self):
        for estimator in (direct_depth, pooled_ratio):
            self.assertTrue(estimator(np.ones((5, 4)), self.rows)["failed"].all())
            for bad in (np.empty((0, 4)), np.ones((2, 3)), np.full((2, 4), np.nan)):
                with self.assertRaises(ValueError):
                    estimator(bad, self.rows)
            with self.assertRaises(ValueError):
                estimator(self.clean, -self.rows)

    def test_negative_nuisance_rates_are_allowed_and_reported(self):
        fit = direct_depth(-self.clean, self.rows)
        assert_allclose(fit["weights"][0], ADOPTED[:2], atol=1e-9)
        self.assertTrue(fit["negative_rate"].all())


if __name__ == "__main__":
    unittest.main()
