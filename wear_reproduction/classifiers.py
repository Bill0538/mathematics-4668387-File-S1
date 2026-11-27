"""Anonymized pressure and composite detectors; no external data access."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .common import FloatArray
from .signal_kernels import _apply_lowpass_filter, _binseg_cpu_l2

SIGNALS = ("journal_pressure", "hydraulic_pressure", "feed_rate", "bowl_dp",
           "classifier_speed", "classifier_speed_setpoint")


class Bucket(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    day: FiniteFloat
    active_seconds: FiniteFloat = Field(ge=0, le=600)
    pressure_count: FiniteFloat = Field(ge=0, le=600)
    pressure_sum: FiniteFloat = Field(ge=0)
    journal_pressure: FiniteFloat | None = None
    hydraulic_pressure: FiniteFloat | None = None
    feed_rate: FiniteFloat | None = None
    bowl_dp: FiniteFloat | None = None
    classifier_speed: FiniteFloat | None = None
    classifier_speed_setpoint: FiniteFloat | None = None


class BucketInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    synthetic: bool = False
    calibration_end_day: FiniteFloat = 65.
    end_day: FiniteFloat = 291.
    buckets: tuple[Bucket, ...] = Field(min_length=8)


def detect(score: FloatArray, thresholds: FloatArray) -> list[dict]:
    """Events become available after the bucket; only upward transitions trigger."""
    events = []
    previous = 0
    for i, value in enumerate(score):
        category = int(np.searchsorted(thresholds, value, side="right")) if np.isfinite(value) else 0
        if category > previous:
            events.append({"index": i + 1, "severity": ("", "L", "M", "H")[category],
                           "score": float(value), "source_active_seconds": None})
        previous = category
    return events


def regimes(events: list[dict], length: int, hours: int) -> NDArray:
    """Maximum-priority finite calendar windows, all boundaries bucket aligned."""
    regime = np.full(length, 2, dtype=np.int64)
    for event in events:
        left = event["index"]
        right = min(length, left + hours * 6)
        c = {"H": 0, "M": 1, "L": 2}[event["severity"]]
        regime[left:right] = np.minimum(regime[left:right], c)
    return regime


def pressure_detector(data: BucketInput) -> dict:
    """Original trailing six-bucket count/sum and first-interval quantiles."""
    day = np.array([b.day for b in data.buckets])
    active = np.array([b.active_seconds for b in data.buckets])
    pcount = np.array([b.pressure_count for b in data.buckets])
    psum = np.array([b.pressure_sum for b in data.buckets])
    assert np.allclose(np.diff(day), 1 / 144, atol=1e-12, rtol=0)
    assert np.array_equal(active, pcount), "Active pressure missing; exposure uncertainty must be extended"
    train = (day >= 0) & (day < data.calibration_end_day)
    pref = float(psum[train].sum() / pcount[train].sum())
    trailing_sum = np.convolve(psum, np.ones(6), "full")[:len(day)]
    trailing_count = np.convolve(pcount, np.ones(6), "full")[:len(day)]
    score = np.full(len(day), np.nan)
    valid = (trailing_count >= 300) & (pcount > 0)
    score[valid] = trailing_sum[valid] / trailing_count[valid] / pref
    thresholds = np.quantile(score[train & valid], [.75, .90, .98])
    events = detect(score, thresholds)
    for event in events:
        event["source_active_seconds"] = int(trailing_count[event["index"] - 1])
        event["available_day"] = float(day[0] + event["index"] / 144)
    regime = regimes(events, len(day), 24)
    exposure = psum / pref / 3600
    masks = [(day >= lo) & (day < hi) for lo, hi in
             ((0, data.calibration_end_day), (data.calibration_end_day, data.end_day))]
    E = [[float(exposure[m & (regime == c)].sum()) for c in range(3)] for m in masks]
    return {"events": events, "regime": regime.tolist(), "E_HML": E,
            "thresholds_LMH": thresholds.tolist(), "pressure_reference": pref,
            "score": [float(v) if np.isfinite(v) else None for v in score]}


def composite_detector(data: BucketInput) -> dict:
    """Original active-bucket composite normalization, FIR and binary segmentation."""
    day = np.array([b.day for b in data.buckets])
    active = np.array([b.active_seconds for b in data.buckets])
    values = np.array([[getattr(b, name) for name in SIGNALS] for b in data.buckets], dtype=float)
    assert np.allclose(np.diff(day), 1 / 144, atol=1e-12, rtol=0)
    primary = (day >= 0) & (day < data.end_day)
    selected = np.flatnonzero(primary & (active > 0))
    assert np.isfinite(values[selected]).all(), "Nonfinite active signal; do not impute"
    train = (day >= 0) & (day < data.calibration_end_day) & (active > 0)
    means = np.average(values[train], axis=0, weights=active[train])
    assert np.all(means > 0)
    normalized = values[selected] / means
    jp, hp, feed, bowl, speed, control = normalized.T
    amwi = ((jp + hp) / 2) * feed * bowl * ((speed + control) / 2)
    first = day[selected] < data.calibration_end_day
    amwi_mean = float(np.average(amwi[first], weights=active[selected[first]]))
    amwi_std = float(np.sqrt(np.average((amwi[first] - amwi_mean)**2,
                                       weights=active[selected[first]])))
    assert amwi_std > 0
    filtered = _apply_lowpass_filter((amwi - amwi_mean) / amwi_std, cutoff=.05, fs=1., order=2)
    sigma2 = float(np.mean(np.diff(filtered)**2) / 2)
    penalty = float(2 * sigma2 * np.log(len(selected)))
    points = _binseg_cpu_l2(filtered, penalty, min_size=30)
    events = composite_events(filtered, selected, day, points)
    return {"events": events, "regime": regimes(events, len(day), 24).tolist(),
            "sigma2_vN": sigma2, "penalty": penalty, "change_points": points,
            "active_indices": selected.tolist(), "filtered_amwi": filtered.tolist()}


def composite_events(filtered, selected, day, points) -> list[dict]:
    """Offline jumps use up to 50 active samples on either side, as originally archived."""
    events = []
    for point in points:
        left = filtered[max(0, point - 50):point].mean()
        right = filtered[point:min(len(filtered), point + 50)].mean()
        if right > left:
            score = float(abs(right - left))
            severity = ("L", "M", "H")[int(score >= .7) + int(score >= 1.5)]
            events.append({"index": int(selected[point]), "start_day": float(day[selected[point]]),
                           "severity": severity, "score": score})
    return events


def main() -> None:
    data = BucketInput.model_validate_json(Path(sys.argv[1]).read_text())
    result = {"synthetic": data.synthetic, "pressure": pressure_detector(data),
              "composite": composite_detector(data)}
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
