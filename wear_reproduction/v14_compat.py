"""Compatibility radii (11)-(12) and the centre-station wear ratio over the confirmed-shutdown exposure interval."""
import json

import numpy as np

from .common import OUT, observations

bounds = json.loads((OUT / "v14_bounds.json").read_text())["bounds"]["operating"]
low, recorded, high = (bounds[k]["rho"] for k in ("lower", "recorded", "upper"))
y = observations().transpose(1, 0, 2)
y0, y1, y2 = y[:, 0], y[:, 1], y[:, 2]
a, c = y1 - y0, y2 - y1
floor = np.maximum.reduce([0.5 * np.maximum(y0 - y1, 0), 0.5 * np.maximum(y1 - y2, 0), 0.5 * np.maximum(y0 - y2, 0)])
grid = np.linspace(low, high, 200001)


def radius(rows):
    values = np.array([np.maximum(floor[rows], np.abs(c[rows] - q * a[rows]) / (2 * (1 + q))).max() for q in grid])
    i = int(values.argmin())
    return {"floor_mm": float(floor[rows].max()), "minimum_mm": float(values[i]), "minimizing_ratio": float(grid[i])}


result = {"interval": [low, high], "rollers": {f"roller_{r + 1}": radius([r]) for r in range(3)}, "pooled": radius([0, 1, 2])}
centre = ((y2[:, 3:6] - y1[:, 3:6]).mean() / (y1[:, 3:6] - y0[:, 3:6]).mean()) / recorded
result["centre_wear_ratio_range"] = [float(centre * recorded / high), float(centre * recorded / low)]
result["centre_wear_ratio_recorded"] = float(centre * recorded / recorded)
(OUT / "v14_compat.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
