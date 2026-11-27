"""Global profiled depth LS for full-rank exposure designs."""
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray


class EstimatorResult(TypedDict):
    weights: NDArray[np.float64]
    failed: NDArray[np.bool_]
    boundary: NDArray[np.bool_]
    reason: str
    negative_rate: NotRequired[NDArray[np.bool_]]

VERTICES = np.array([[1., 1.], [3., 1.], [3., 3.]])


def in_domain(weights, tolerance=1e-9):
    w = np.asarray(weights)
    return ((w[..., 1] >= 1 - tolerance) & (w[..., 0] <= 3 + tolerance)
            & (w[..., 0] >= w[..., 1] - tolerance))


def boundary(weights, tolerance=1e-7):
    w = np.asarray(weights)
    return in_domain(w) & ((abs(w[..., 1] - 1) <= tolerance)
                           | (abs(w[..., 0] - 3) <= tolerance)
                           | (abs(w[..., 0] - w[..., 1]) <= tolerance))


def validate(depths, rows):
    y, e = np.asarray(depths, dtype=float), np.asarray(rows, dtype=float)
    if y.ndim == 2:
        y = y[None]
    if y.ndim != 3 or y.shape[-1] != 4 or not y.shape[-2]:
        raise ValueError("depths must have shape (replicates, stations, 4)")
    if e.shape != (3, 3) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError("rows must be a finite nonnegative 3 by 3 exposure matrix")
    if not y.shape[0] or not np.isfinite(y).all():
        raise ValueError("depths must be nonempty and finite")
    return y, e


def _result(weights, failed, ordered, reason) -> EstimatorResult:
    weights = np.array(weights, dtype=float, copy=True)
    weights[failed] = np.nan
    return {"weights": weights, "failed": failed,
            "boundary": boundary(weights) if ordered else np.zeros(len(weights), bool),
            "reason": reason}


def _unidentified(n, ordered) -> EstimatorResult:
    return _result(np.full((n, 2), np.nan), np.ones(n, bool), ordered,
                   "rank_deficient_exposure")


def pooled_ratio(depths, rows, ordered=False) -> EstimatorResult:
    """Original pooled ratios; ordered fit minimizes ||B v - beta|| squared."""
    y, e = validate(depths, rows)
    if np.linalg.matrix_rank(e) < 3:
        return _unidentified(len(y), ordered)
    d = np.diff(y, axis=-1)
    denominator = (d[..., 0] ** 2).sum(axis=1)
    valid = denominator > 0
    q = (d[..., :1] * d[..., 1:]).sum(axis=1) / np.where(valid, denominator, 1)[:, None]
    b = e[None, 1:, :2] - q[..., None] * e[0, :2]
    beta = q * e[0, 2] - e[None, 1:, 2]
    det = b[:, 0, 0] * b[:, 1, 1] - b[:, 0, 1] * b[:, 1, 0]
    valid &= abs(det) > 1e-12 * np.linalg.norm(b, axis=(1, 2)) ** 2
    safe = np.where(valid, det, 1)
    w = np.column_stack([(beta[:, 0] * b[:, 1, 1] - beta[:, 1] * b[:, 0, 1]) / safe,
                         (b[:, 0, 0] * beta[:, 1] - b[:, 1, 0] * beta[:, 0]) / safe])
    if ordered:
        candidates = [np.where((valid & in_domain(w))[:, None], w, VERTICES[0])]
        for start, stop in zip(VERTICES, np.roll(VERTICES, -1, axis=0)):
            direction = stop - start
            bd = b @ direction
            residual = beta - b @ start
            norm = (bd ** 2).sum(axis=1)
            t = (bd * residual).sum(axis=1) / np.where(norm > 0, norm, 1)
            candidates.append(start + np.clip(t, 0, 1)[:, None] * direction)
        candidates = np.stack(candidates, axis=1)
        loss = ((np.einsum("rij,rcj->rci", b, candidates) - beta[:, None]) ** 2).sum(axis=-1)
        w = candidates[np.arange(len(y)), loss.argmin(axis=1)]
        valid = denominator > 0
    return _result(w, ~valid, ordered, "zero_reference_or_singular_relation")


def _edge_parameters(a, b, c, d, e, f):
    """Stationary roots of (a t²+b t+c)/(d t²+e t+f), in [0,1]."""
    aa, bb, cc = a * e - b * d, 2 * (a * f - c * d), b * f - c * e
    scale = np.maximum.reduce([abs(aa), abs(bb), abs(cc), np.ones_like(aa)])
    linear = abs(aa) <= 1e-13 * scale
    discriminant = bb ** 2 - 4 * aa * cc
    root = np.sqrt(np.maximum(discriminant, 0))
    stable = -.5 * (bb + np.copysign(root, bb))
    first = stable / np.where(linear, 1, aa)
    second = cc / np.where(abs(stable) > 0, stable, 1)
    first = np.where(linear, -cc / np.where(abs(bb) > 1e-13 * scale, bb, 1), first)
    for t in (first, second):
        good = ((discriminant >= 0) | linear) & (t >= 0) & (t <= 1)
        yield np.where(good, t, 0)


def direct_depth(depths, rows, ordered=False) -> EstimatorResult:
    """Fit y[n,q]=b[n]+K[n]*cumulative_exposure[q]@w, w_L=1.

    Both nuisance coefficients are unrestricted. Centering profiles intercepts;
    the leading temporal eigenvector profiles rates globally. The ordered
    triangle's maximum is either that direction or a stationary edge point.
    """
    y, e = validate(depths, rows)
    if np.linalg.matrix_rank(e) < 3:
        return _unidentified(len(y), ordered)
    cumulative = np.vstack([np.zeros(3), np.cumsum(e, axis=0)])
    centered = cumulative - cumulative.mean(axis=0)
    q, r = np.linalg.qr(centered, mode="reduced")
    yc = y - y.mean(axis=-1, keepdims=True)
    projected = yc @ q
    scatter = np.swapaxes(projected, -1, -2) @ projected
    eigenvalues, vectors = np.linalg.eigh(scatter)
    direction = vectors[..., -1] @ np.linalg.inv(r).T
    normalizable = abs(direction[:, 2]) > 1e-12 * np.linalg.norm(direction, axis=1)
    w = direction[:, :2] / np.where(normalizable, direction[:, 2], 1)[:, None]
    unique = eigenvalues[:, -1] - eigenvalues[:, -2] > 1e-12 * np.maximum(eigenvalues[:, -1], 1)
    if ordered:
        candidates = [np.where((normalizable & in_domain(w))[:, None], w, VERTICES[0])]
        for start, stop in zip(VERTICES, np.roll(VERTICES, -1, axis=0)):
            v0, dv = r @ np.r_[start, 1.], r @ np.r_[stop - start, 0.]
            a = np.einsum("i,rij,j->r", dv, scatter, dv)
            b = 2 * np.einsum("i,rij,j->r", dv, scatter, v0)
            c = np.einsum("i,rij,j->r", v0, scatter, v0)
            d, ee, f = dv @ dv, 2 * dv @ v0, v0 @ v0
            for t in (np.zeros(len(y)), np.ones(len(y)), *_edge_parameters(a, b, c, d, ee, f)):
                candidates.append(start + t[:, None] * (stop - start))
        candidates = np.stack(candidates, axis=1)
        full = np.concatenate([candidates, np.ones((*candidates.shape[:2], 1))], axis=-1)
        directions = full @ r.T
        score = np.einsum("rci,rij,rcj->rc", directions, scatter, directions)
        score /= (directions ** 2).sum(axis=-1)
        w = candidates[np.arange(len(y)), score.argmax(axis=1)]
        normalizable = np.ones(len(y), bool)
    fit = _result(w, ~(unique & normalizable), ordered, "nonunique_direction_or_infinite_weights")
    safe_w = np.where(fit["failed"][:, None], VERTICES[0], fit["weights"])
    x = np.column_stack([safe_w, np.ones(len(y))]) @ centered.T
    rates = np.einsum("rnt,rt->rn", yc, x) / (x ** 2).sum(axis=1)[:, None]
    fit["negative_rate"] = (rates < -1e-12).any(axis=1) & ~fit["failed"]
    return fit


def depth_loss(depths, rows, weights):
    """Independent scalar objective for reference optimization and diagnostics."""
    y, e = validate(depths, rows)
    if len(y) != 1:
        raise ValueError("reference objective accepts one replicate")
    x = np.r_[0., np.cumsum(e @ np.r_[weights, 1.])]
    design = np.column_stack([np.ones(4), x])
    coefficients = np.linalg.lstsq(design, y[0].T, rcond=None)[0]
    return float(((y[0].T - design @ coefficients) ** 2).sum())
