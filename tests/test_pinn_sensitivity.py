"""Independent mathematical checks for normalization and prefix-only training."""
import unittest
from dataclasses import replace

import numpy as np

from wear_reproduction.common import exact_fit
from wear_reproduction.pinn_core import Forcing, tensor
from wear_reproduction.pinn_sensitivity import alpha_for, curvature, fit, settings
from wear_reproduction.rev_pinn import Problem, total_exposure_ratio


class SensitivityTests(unittest.TestCase):
    def test_mean_sum_scaling(self):
        rng = np.random.default_rng(9)
        b, d, target = rng.uniform(1, 3, (3, 3, 10))
        y = np.stack((target, target+1))
        residual = np.stack((b, b+d))-y
        for weight in (0., .001, .01, .1):
            neural = np.mean(residual**2)+weight*curvature(tensor(d)).item()
            regression = np.sum(residual**2)+alpha_for(weight)*np.sum(np.diff(d, n=2)**2)
            self.assertAlmostEqual(neural*60, regression, places=11)

    def test_affine_curvature_zero(self):
        affine = tensor(np.tile(np.arange(10.), (3, 1)))
        self.assertEqual(curvature(affine).item(), 0.)

    def test_exact_fit_downward_is_joint_projection(self):
        prefix = np.stack((np.full((3, 10), 4.), np.full((3, 10), 2.)))
        answer = exact_fit(prefix)
        np.testing.assert_array_equal(answer.b, 3.)
        np.testing.assert_array_equal(answer.d, 0.)

    def test_hard_residual_and_forcing_invariance(self):
        y = np.stack((np.full((3, 10), 3.), np.full((3, 10), 5.)))
        f = Forcing(np.array([0., 1., 3.]), np.ones(2))
        _, a = fit(Problem(y, f, 1., 1., 3.), 11, updates=2, warm_updates=2)
        _, b = fit(Problem(y, f, 7., 9., 27.), 11, updates=2, warm_updates=2)
        np.testing.assert_array_equal(a["prediction_mm"], b["prediction_mm"])
        self.assertEqual(a["residual_scaled"], 0.)
        self.assertEqual(a["parameter_count"] > a["active_parameter_count"], True)

    def test_separate_sweeps(self):
        self.assertEqual(len(settings()), 6)
        self.assertTrue(all(s == .01 or r == 1. for s, r in settings()))

    def test_evaluation_ratio_requires_a_known_total_exposure(self):
        prefix = np.zeros((2, 3, 10))
        forcing = Forcing(np.array([0., 1., 3.]), np.ones(2))
        for a1, total, expected in ((2.5, 7.5, 3.), (4., 10., 2.5)):
            problem = Problem(prefix, forcing, a1, a1, total)
            self.assertEqual(total_exposure_ratio(problem), expected)
        with self.assertRaisesRegex(ValueError, "known total exposure"):
            total_exposure_ratio(replace(problem, hard_total_exposure=None))


if __name__ == "__main__":
    unittest.main()
