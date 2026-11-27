"""Depth-law invariants independent of reported field loss."""
import unittest

import numpy as np
import torch

from wear_reproduction.depth_sensitivity import (
    exact_start,
    fit_depth,
    grow,
    penalty_value,
)
from wear_reproduction.pinn_core import tensor
from wear_reproduction.pinn_sensitivity import fit
from wear_reproduction.rev_pinn import problem_for


class DepthTests(unittest.TestCase):
    def test_exact_start_recovers_monotone_depths(self):
        b = np.arange(30.).reshape(3, 10)+2
        y = np.stack((b, b+3))
        for beta in (0., .001, .2):
            anchor, u = exact_start(y, beta)
            np.testing.assert_allclose(grow(anchor, u, beta), y[1], atol=1e-12)

    def test_zero_beta_and_small_beta_limit(self):
        b, u = np.ones((3, 10))*5, np.ones((3, 10))*2
        np.testing.assert_array_equal(grow(b, u, 0., 3.), b+3*u)
        np.testing.assert_allclose(grow(b, u, 1e-10, 3.), b+3*u, rtol=1e-8)

    def test_depth_ode_derivative(self):
        b, u, beta, c, epsilon = 5., 2., .1, .7, 1e-6
        derivative = (grow(b, u, beta, c+epsilon)-grow(b, u, beta, c-epsilon))/(2*epsilon)
        self.assertAlmostEqual(derivative, u*(1+beta*grow(b, u, beta, c)), places=8)

    def test_beta_zero_penalty_does_not_subtract_anchor(self):
        b = tensor(np.full((3, 10), 1e16))
        u = tensor(np.tile(np.linspace(1., 3., 10)**2, (3, 1)))
        self.assertTrue(torch.equal(penalty_value(b, u, 0., "coefficient"),
                                    penalty_value(b, u, 0., "increment")))

    def test_penalty_coordinates_coincide_only_at_beta_zero(self):
        b = tensor(np.tile(np.linspace(3, 8, 10)**2, (3, 1)))
        u = tensor(np.tile(np.linspace(1, 3, 10)**2, (3, 1)))
        torch.testing.assert_close(penalty_value(b, u, 0., "coefficient"),
                                   penalty_value(b, u, 0., "increment"))
        self.assertGreater(penalty_value(b, u, .1, "increment"),
                           penalty_value(b, u, .1, "coefficient"))
        self.assertEqual(penalty_value(b, u, .1, "none").item(), 0.)

    def test_beta_zero_matches_linear_training(self):
        problem = problem_for("operating")
        _, linear = fit(problem, 11, updates=3, warm_updates=3)
        for mode in ("coefficient", "increment"):
            depth = fit_depth(problem.prefix, 0., 11, mode, updates=3, warm_updates=3)
            np.testing.assert_allclose(depth["b_mm"], linear["b_mm"], atol=1e-13)
            np.testing.assert_allclose(depth["u_mm"], linear["d_mm"], atol=1e-13)
            self.assertAlmostEqual(depth["objective"], linear["objective"], places=13)


if __name__ == "__main__":
    unittest.main()
