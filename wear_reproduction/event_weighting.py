"""Finite-window event weighting and conditional wear-margin time."""

import itertools
from dataclasses import dataclass
from math import isfinite

from .event_config import EventWeightConfig


@dataclass(frozen=True, slots=True)
class EventExposure:
    """An event interval with bounded importance and confidence."""

    start_hours: float
    end_hours: float
    importance: float
    confidence: float

    def __post_init__(self) -> None:
        values = (self.start_hours, self.end_hours, self.importance, self.confidence)
        if not all(isfinite(v) for v in values):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        if self.end_hours <= self.start_hours or not (0 <= self.importance <= 1 and 0 <= self.confidence <= 1):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class WearForecast:
    """Rate and duty assumptions for a forecast."""

    start_hours: float
    baseline_rate_mm_per_h: float
    duty_fraction: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.start_hours, self.baseline_rate_mm_per_h, self.duty_fraction)):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        if self.baseline_rate_mm_per_h < 0 or not 0 <= self.duty_fraction <= 1:
            message = "Invalid finite event policy or interval"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class EventWearModel:
    """Maximum-priority event weighting over finite intervals."""

    policy: EventWeightConfig
    events: tuple[EventExposure, ...]

    def multiplier(self, hour: float) -> float:
        importance = max((e.importance * e.confidence for e in self.events
                          if e.start_hours <= hour < e.end_hours), default=0.0)
        return min(self.policy.max_multiplier, 1.0 + self.policy.gain * importance)

    def _boundaries(self, start: float, end: float) -> list[float]:
        return sorted({start, end} | {t for e in self.events
                                     for t in (e.start_hours, e.end_hours) if start < t < end})

    def integrated_multiplier(self, start: float, end: float) -> float:
        """Integrate the multiplier on a boundary-aligned interval."""
        if not isfinite(start) or not isfinite(end) or end < start:
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        points = self._boundaries(start, end)
        return sum((right - left) * self.multiplier(left)
                   for left, right in itertools.pairwise(points))

    def remaining_hours(self, remaining_mm: float, forecast: WearForecast) -> float | None:
        """Time to exhaust a wear margin under the specified rate and duty."""
        if not isfinite(remaining_mm):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        if remaining_mm <= 0:
            return 0.0
        rate = forecast.baseline_rate_mm_per_h * forecast.duty_fraction
        if rate == 0:
            return None
        start = forecast.start_hours
        end = max((e.end_hours for e in self.events), default=start)
        points = self._boundaries(start, max(start, end))
        remaining = remaining_mm
        for left, right in itertools.pairwise(points):
            weighted_rate = rate * self.multiplier(left)
            damage = weighted_rate * (right - left)
            if remaining <= damage:
                return left - start + remaining / weighted_rate
            remaining -= damage
        return max(start, end) - start + remaining / rate
