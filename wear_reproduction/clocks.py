"""Clock totals from the released sufficient statistics."""
import json

import numpy as np

from .common import PACKAGE


def exposures() -> dict[str, np.ndarray]:
    data = json.loads((PACKAGE / "data/exposure_rows.json").read_text())
    E = np.array(data["main_pressure_classifier"]["event_window_hours"]["24"])
    return {"calendar": np.array([65., 226.]) * 24,
            "operating": np.diff(data["operating_hours_cumulative"]),
            "pressure": E @ np.ones(3),
            "two_level": E @ np.array([10 / 7, 10 / 7, 1.]),
            "three_level": E @ np.array([15 / 7, 10 / 7, 1.])}


def cumulative() -> dict[str, np.ndarray]:
    return {name: np.r_[0., np.cumsum(values)] for name, values in exposures().items()}
