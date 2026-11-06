"""One monotonic training budget shared by candidate, assessment and refit work."""

import math
from collections.abc import Callable
from datetime import datetime, timezone
from time import monotonic
from typing import Literal

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext


class TrainingStopped(FrameworkError):
    def __init__(self, reason: Literal["deadline", "cancelled"]):
        self.reason = reason
        super().__init__(
            "RESOURCE_LIMIT",
            path="ml.tuning.timeout_seconds" if reason == "deadline" else "ml.cancellation",
        )


class TrainingBudget:
    def __init__(
        self,
        context: RunContext,
        timeout_seconds: float,
        *,
        clock: Callable[[], float] = monotonic,
        utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        if type(timeout_seconds) not in {int, float}:
            raise ConfigError("ml.tuning.timeout_seconds", "positive_finite_number_required")
        try:
            duration = float(timeout_seconds)
        except OverflowError as cause:
            raise ConfigError(
                "ml.tuning.timeout_seconds", "positive_finite_number_required"
            ) from cause
        if not math.isfinite(duration) or duration <= 0:
            raise ConfigError("ml.tuning.timeout_seconds", "positive_finite_number_required")
        self._clock = clock
        self._cancelled = context.cancelled
        if context.deadline is not None:
            duration = min(duration, (context.deadline - utc_now()).total_seconds())
        self._expires = clock() + max(0.0, duration)

    def remaining(self) -> float:
        return max(0.0, self._expires - self._clock())

    def check(self) -> None:
        if self._cancelled is not None:
            try:
                cancelled = self._cancelled()
                if type(cancelled) is not bool:
                    raise TypeError("boolean_cancellation_required")
            except Exception as cause:
                raise FrameworkError("EXECUTION_FAILED", path="ml.cancellation") from cause
            if cancelled:
                raise TrainingStopped("cancelled")
        if self.remaining() <= 0:
            raise TrainingStopped("deadline")
