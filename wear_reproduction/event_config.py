from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class EventWeightConfig:
    """Finite event-window policy, copied without algorithm changes."""

    gain: float = 0.5
    max_multiplier: float = 1.5
    duration_hours: float = 24.0
    importance_low: float = 0.2
    importance_mid: float = 0.5
    importance_high: float = 1.0

    def __post_init__(self) -> None:
        values = (self.gain, self.max_multiplier, self.duration_hours,
                  self.importance_low, self.importance_mid, self.importance_high)
        if not all(isfinite(v) for v in values):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        if not (0 <= self.gain <= 10 and 1 <= self.max_multiplier <= 10
                and 0 < self.duration_hours <= 8760):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
        if not (0 <= self.importance_low <= self.importance_mid <= self.importance_high <= 1):
            message = "Invalid finite event policy or interval"
            raise ValueError(message)
