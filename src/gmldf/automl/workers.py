"""One monotonic training budget shared by candidate, assessment and refit work."""

import math
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, TrainingResult


class TrainingStopped(FrameworkError):
    def __init__(self, reason: Literal["deadline", "cancelled"]):
        self.reason = reason
        self.worker_pid: int | None = None
        self.worker_exitcode: int | None = None
        self.evaluated_result: TrainingResult | None = None
        super().__init__(
            "RESOURCE_LIMIT",
            path="ml.tuning.timeout_seconds" if reason == "deadline" else "ml.cancellation",
        )


class TrainingFailed(FrameworkError):
    def __init__(self, cause: FrameworkError, evaluated_result: TrainingResult):
        self.evaluated_result = evaluated_result
        super().__init__(**cause.error.model_dump(exclude={"message"}))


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
        self._context = context
        self._timeout_seconds = duration
        self._clock = clock
        self._cancelled = context.cancelled
        if context.deadline is not None:
            duration = min(duration, (context.deadline - utc_now()).total_seconds())
        self._expires = clock() + max(0.0, duration)

    def require_binding(self, context: RunContext, timeout_seconds: float | None = None) -> None:
        if context is not self._context:
            raise ConfigError("ml.tuning", "budget_context_mismatch")
        if timeout_seconds is not None and self._timeout_seconds > timeout_seconds:
            raise ConfigError("ml.tuning.timeout_seconds", "budget_exceeds_configured_timeout")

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


def _require_process_mode():
    if os.name != "posix" or not hasattr(os, "killpg") or getattr(sys, "frozen", False):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.worker")


def _signal_group(process, signum) -> bool:
    try:
        os.killpg(process.pid, signum)
        return True
    except ProcessLookupError:
        return False
    except OSError as cause:
        if signum == 0 and isinstance(cause, PermissionError):
            return True  # A denied probe cannot establish group disappearance.
        raise FrameworkError("RESOURCE_LIMIT", path="ml.worker.stop") from cause


def _wait_group(process, timeout) -> bool:
    deadline = monotonic() + timeout
    while True:
        process.poll()
        if not _signal_group(process, 0):
            return True
        if monotonic() >= deadline:
            return False
        sleep(0.01)


def _stop_process(process):
    process.poll()
    if not _signal_group(process, signal.SIGTERM):
        return
    if not _wait_group(process, 0.2):
        _signal_group(process, signal.SIGKILL)
        if not _wait_group(process, 1.0):
            raise FrameworkError("RESOURCE_LIMIT", path="ml.worker.stop")
    process.wait(timeout=1.0)


def _run_process(command, budget, *, cwd=None):
    _require_process_mode()
    budget.check()
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as cause:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.worker") from cause
    try:
        while process.poll() is None:
            budget.check()
            try:
                process.wait(timeout=min(0.05, budget.remaining()))
            except subprocess.TimeoutExpired:
                continue
        budget.check()
        return process.returncode
    except TrainingStopped as cause:
        _stop_process(process)
        cause.worker_pid = process.pid
        cause.worker_exitcode = process.returncode
        raise
    finally:
        _stop_process(process)


def require_worker_support(budget: TrainingBudget) -> None:
    code = _run_process([sys.executable, "-I", "-c", "import gmldf.automl._worker_entry"], budget)
    if code != 0:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.worker")


def run_in_worker(function: Callable, *args, budget: TrainingBudget, **kwargs):
    """Run library-owned code with private IPC; never load user-supplied pickle files."""
    _require_process_mode()
    budget.check()
    try:
        with tempfile.TemporaryDirectory(prefix="gmldf-worker-") as directory:
            root = Path(directory)
            job, output = root / "job.pickle", root / "result.pickle"
            descriptor = os.open(job, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                try:
                    pickle.dump((function, args, kwargs), stream, protocol=pickle.HIGHEST_PROTOCOL)
                except (pickle.PickleError, AttributeError, TypeError) as cause:
                    raise FrameworkError(
                        "CAPABILITY_UNSUPPORTED", path="execution.worker"
                    ) from cause
            code = _run_process(
                [sys.executable, "-I", "-m", "gmldf.automl._worker_entry", str(job), str(output)],
                budget,
                cwd=root,
            )
            if code != 0:
                raise FrameworkError("EXECUTION_FAILED", path="ml.worker")
            with output.open("rb") as stream:
                status, payload = pickle.load(stream)
            budget.check()
            if status == "failed":
                raise FrameworkError(**payload.model_dump(exclude={"message"}))
            if status != "succeeded":
                raise FrameworkError("EXECUTION_FAILED", path="ml.worker")
            return payload
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.worker") from cause
