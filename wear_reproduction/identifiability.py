"""Projective ranks, null-space compensation and temporal data partitions."""
from __future__ import annotations

import numpy as np

from .common import (
    PACKAGE,
    FloatArray,
    exact_fit,
    observations,
    save_json,
    save_rows,
)


def jacobian(E: FloatArray, K: FloatArray, w: FloatArray) -> FloatArray:
    a = E @ w
    result = np.zeros((len(K) * len(E), len(K) + 2))
    for n, k in enumerate(K):
        block = slice(n * len(E), (n + 1) * len(E))
        result[block, n] = a
        result[block, -2:] = k * E[:, :2]
    return result


def orbit(E: FloatArray, v: FloatArray, w: FloatArray) -> list[dict]:
    """Equation 6 with positive ordered weights inside the declared box."""
    rows = []
    for delta in np.linspace(-8, 8, 1601):
        scale = float(1 + delta * v[2])
        if scale <= 0:
            continue
        new = (w + delta * v) / scale
        if 1 <= new[1] <= new[0] <= 3:
            error = float(np.max(np.abs(scale * (E @ new) - E @ w)))
            rows.append({"delta": float(delta), "scale_K": scale,
                         "w_H": float(new[0]), "w_M": float(new[1]), "w_L": float(new[2]),
                         "maximum_exposure_compensation_error": error})
    assert len(rows) > 2
    return rows


def main() -> None:
    weights = np.array([15 / 7, 10 / 7, 1.])
    K = np.linspace(.1, .6, 6)
    cases = {"full_rank": np.array([[1, 2, 3], [3, 2, 1], [2, 5, 1], [4, 1, 3.]], float),
             "rank_two": np.array([[1, 2, 3], [3, 2, 1.]], float),
             "absent_H": np.array([[0, 2, 3], [0, 4, 1.]], float),
             "proportional": np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9.]], float)}
    manufactured = []
    for name, E in cases.items():
        D = K[:, None] * (E @ weights)
        rank = int(np.linalg.matrix_rank(E))
        item = {"case": name, "E": E.tolist(), "exposure_rank": rank,
                "jacobian_rank": int(np.linalg.matrix_rank(jacobian(E, K, weights))),
                "theorem_rank": len(K) + rank - 1, "true_weights": weights.tolist()}
        assert item["jacobian_rank"] == item["theorem_rank"]
        if rank == 3:
            product = np.linalg.lstsq(E, D[0], rcond=None)[0]
            recovered = product / product[2]
            recovered_k = D[:, 0] / (E @ recovered)[0]
            item.update({"recovered_weights": recovered.tolist(),
                         "maximum_weight_error": float(np.max(np.abs(recovered - weights))),
                         "maximum_K_error": float(np.max(np.abs(recovered_k - K)))})
            assert item["maximum_weight_error"] < 1e-12
        else:
            v = np.linalg.svd(E, full_matrices=True)[2][rank]
            future = np.eye(3)[int(np.argmax(np.abs(v)))]
            profile = orbit(E, v, weights)
            for row in profile:
                w = np.array([row["w_H"], row["w_M"], 1.])
                row["future_station1_increment"] = float(K[0] * row["scale_K"] * (future @ w))
            predictions = [row["future_station1_increment"] for row in profile]
            item.update({"null_vector": v.tolist(), "future_E": future.tolist(),
                         "future_prediction_range": [min(predictions), max(predictions)],
                         "maximum_training_fit_difference": max(x["maximum_exposure_compensation_error"] for x in profile) * float(K.max()),
                         "orbit": profile})
            assert item["maximum_training_fit_difference"] < 1e-12
            assert max(predictions) - min(predictions) > 1e-4
        manufactured.append(item)
    data = __import__("json").loads((PACKAGE / "data/exposure_rows.json").read_text())
    inputs = {"y_train": observations()[:2], "exposure": np.array(data["main_pressure_classifier"]["event_window_hours"]["24"])}
    E = inputs["exposure"]
    illustrative_K = np.linspace(.001, .005, 30)
    ranks = [int(np.linalg.matrix_rank(jacobian(E[:m], illustrative_K, weights))) for m in (1, 2)]
    assert ranks == [30, 31]
    fit = exact_fit(inputs["y_train"])
    k = fit.d.ravel() / (E[0] @ weights)
    v_train = E[1] - E[0] * np.dot(E[0], E[1]) / np.dot(E[0], E[0])
    v_train /= np.linalg.norm(v_train)
    profile = orbit(E[:1], v_train, weights)
    predictions = []
    for row in profile:
        w = np.array([row["w_H"], row["w_M"], 1.])
        new_k = k * row["scale_K"]
        fitted = np.stack((fit.b.ravel(), fit.b.ravel() + new_k * (E[0] @ w)))
        row["training_mse_mm2"] = float(np.mean((fitted.reshape(2, 3, 10) - inputs["y_train"])**2))
        p = fit.b.ravel() + new_k * ((E[0] + E[1]) @ w)
        row["prediction_mean_mm"] = float(p.mean())
        row["prediction_max_mm"] = float(p.max())
        predictions.append(p)
    v_both = np.linalg.svd(E, full_matrices=True)[2][-1]
    both = orbit(E, v_both, weights)
    both_spread = []
    for row in both:
        w = np.array([row["w_H"], row["w_M"], 1.])
        both_spread.append(fit.b.ravel() + k * row["scale_K"] * ((E[0] + E[1]) @ w))
    both_prediction_spread = float(np.ptp(both_spread, axis=0).max())
    assert both_prediction_spread < 1e-10
    training_losses = [r["training_mse_mm2"] for r in profile]
    assert max(training_losses) - min(training_losses) < 1e-12
    increments = np.diff(observations(), axis=0).reshape(2, 30).T
    singular = np.linalg.svd(increments, compute_uv=False)
    result = {"manufactured": manufactured,
              "real": {"E": E.tolist(), "positive_illustrative_K": illustrative_K.tolist(),
                       "jacobian_shapes": [[30, 32], [60, 32]], "jacobian_ranks": ranks,
                       "normalized_nullities": [2, 1],
                       "training_only_null_vector": v_train.tolist(),
                       "both_intervals_null_vector": v_both.tolist(),
                       "training_only_profile": profile,
                       "training_loss_spread": max(training_losses) - min(training_losses),
                       "inspection3_max_station_spread_mm": float(np.ptp(predictions, axis=0).max()),
                       "inspection3_prediction_lower_mm": np.min(predictions, axis=0).reshape(3, 10).tolist(),
                       "inspection3_prediction_upper_mm": np.max(predictions, axis=0).reshape(3, 10).tolist(),
                       "both_intervals_null_inspection3_spread_mm": both_prediction_spread,
                       "important_distinction": "The null of both rows cannot change Inspection 3. Its ambiguity affects a NEW mixture. Inspection 3 spread uses the training-row null, since only Inspection 1-2 labels are fit.",
                       "all_data_signed_increment_singular_values_mm": singular.tolist(),
                       "all_data_best_unconstrained_rank1_increment_rmse_mm": float(singular[1] / np.sqrt(60))}}
    save_json("results/identifiability.json", result)
    save_rows("results/real_null_profile.csv", profile)
    print("IDENTIFIABILITY_PASS", ranks, result["real"]["inspection3_max_station_spread_mm"], flush=True)


if __name__ == "__main__":
    main()
