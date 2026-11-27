"""Optional custodian-side export of original scalar reductions; no timeline is bundled."""
import json
import sys

import numpy as np


def main() -> None:
    data = np.load(sys.argv[1], allow_pickle=False)
    day = data["day"]
    mask = (day >= 0) & (day < 291)
    train = mask & (day < 65)
    dt = data["dt_hours"][mask]
    hours = float(data["dt_hours"][train].sum())
    positive = dt > 0
    edges = np.r_[0., np.cumsum(dt[positive] / hours)]
    answer = {}
    for name, weights in {"operating": [1., 1., 1.], "pressure": [1., 1., 1.],
                          "two_level": [10 / 7, 10 / 7, 1.],
                          "three_level": [15 / 7, 10 / 7, 1.]}.items():
        values = np.ones(len(dt)) if name == "operating" else (
            data["pressure_ratio"][mask] * np.asarray(weights)[data["regime"][mask]])
        values = values[positive]
        cumulative = np.r_[0, np.cumsum(np.diff(edges) * values)]
        def integral(point, *, values=values, cumulative=cumulative):
            index = min(np.searchsorted(edges, point, side="right") - 1, len(values) - 1)
            return cumulative[index] + (point - edges[index]) * values[index]
        answer[name] = {"training_hours": hours,
                        "training_exposure": float(integral(1.)) * hours,
                        "total_exposure": float(integral(float(edges[-1]))) * hours}
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
