"""Shared paths, signed observations, exact fit, and result serialization."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from scipy.optimize import lsq_linear

OUT: Final = Path(__file__).resolve().parent.parent / "results"
PACKAGE: Final = OUT.parent
FloatArray = NDArray[np.float64]
Json = None | bool | int | float | str | list["Json"] | dict[str, "Json"]


class Profile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    observed_mm: tuple[FiniteFloat, ...] = Field(min_length=10, max_length=10)


class Roll(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    profiles: tuple[Profile, ...] = Field(min_length=3, max_length=3)


class Readings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    same_stations_all_dates: bool
    rolls: tuple[Roll, ...] = Field(min_length=3, max_length=3)


@dataclass(frozen=True, slots=True)
class Fit:
    b: FloatArray
    d: FloatArray

    def predict(self, ratio: float) -> FloatArray:
        return self.b + self.d * (1 + ratio)


def observations() -> FloatArray:
    """Read the released 90 readings in inspection, roller, station order."""
    with (PACKAGE / "data/table_A1_readings.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 90
    values = np.empty((3, 3, 10), dtype=np.float64)
    occupied = set()
    for row in rows:
        index = (int(row["inspection"]) - 1, int(row["roller"]) - 1, int(row["station"]) - 1)
        assert index not in occupied
        occupied.add(index)
        values[index] = float(row["depth_mm"])
    return values


def exact_fit(prefix: FloatArray, alpha: float = 0.0) -> Fit:
    """Joint raw-reading constrained LS; d=K*A_train, not clipped input data."""
    first, second = prefix
    if alpha == 0:
        d = np.maximum(second - first, 0)
        b = (first + second - d) / 2
        assert np.all(b >= 0)
        return Fit(b, d)
    identity = np.eye(10)
    curvature = np.diff(identity, n=2, axis=0)
    design = np.block([[identity, np.zeros((10, 10))],
                       [identity, identity],
                       [np.zeros((8, 10)), np.sqrt(alpha) * curvature]])
    fitted = []
    for r in range(3):
        solution = lsq_linear(design, np.r_[first[r], second[r], np.zeros(8)],
                              bounds=(0, np.inf), tol=1e-12, max_iter=1000)
        assert solution.success, solution.message
        fitted.append(solution.x)
    values = np.asarray(fitted)
    return Fit(values[:, :10], values[:, 10:])


def save_json(name: str, payload: Json) -> None:
    path = OUT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_rows(name: str, rows: list[dict[str, Json]]) -> None:
    path = OUT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
