"""Deterministic SYNTHETIC bucket fixture, unrelated to operating records."""
import sys
from pathlib import Path

import numpy as np

from .classifiers import Bucket, BucketInput


def fixture() -> BucketInput:
    buckets = []
    for i in range(1200):
        active = 0. if 300 <= i < 480 else 60. if i < 5 else 600.
        level = 1. + .12 * np.sin(i / 13) + (.5 if 600 <= i < 800 else 2. if i >= 1000 else 0.)
        buckets.append(Bucket(day=i / 144, active_seconds=active, pressure_count=active,
            pressure_sum=active * level, journal_pressure=level, hydraulic_pressure=level,
            feed_rate=level, bowl_dp=level, classifier_speed=level, classifier_speed_setpoint=level))
    return BucketInput(synthetic=True, calibration_end_day=2., end_day=1200 / 144,
                       buckets=tuple(buckets))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(fixture().model_dump_json(indent=2) + "\n")
