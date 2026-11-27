"""Original shared-shape estimator and scoring helpers."""
from dataclasses import asdict

import numpy as np
from scipy.optimize import least_squares

from .common import Fit, exact_fit
from .metrics import calculate_metrics


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    return asdict(calculate_metrics(target.ravel(), prediction.ravel()))


def shared_shape(prefix: np.ndarray) -> Fit:
    """Joint nonnegative rank-one increment and anchors; shape normalized post-fit."""
    first, second = prefix
    initial = exact_fit(prefix)
    delta = initial.d
    shape = np.maximum(delta.mean(0), .01)
    shape /= shape.mean()
    scale = np.maximum(delta.mean(1), .01)
    # Positive bounds, including independent latent b; raw observations are not clipped.
    def residual(parameters: np.ndarray) -> np.ndarray:
        b = parameters[:30].reshape(3, 10)
        d = parameters[30:33, None] * parameters[33:][None, :]
        return np.r_[(b - first).ravel(), (b + d - second).ravel()]
    fitted = least_squares(residual, np.r_[initial.b.ravel(), scale, shape],
                           bounds=(0., np.inf), ftol=1e-12, xtol=1e-12, gtol=1e-12,
                           max_nfev=5000)
    assert fitted.success, fitted.message
    b = fitted.x[:30].reshape(3, 10)
    d = fitted.x[30:33, None] * fitted.x[33:][None, :]
    return Fit(b, d)
