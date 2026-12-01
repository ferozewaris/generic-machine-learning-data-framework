"""Invocation limits shared by the public runtime and typed workflow boundary."""

from datetime import datetime, timedelta, timezone

from gmldf.core.config import ConfigError, ExecutionSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext


def apply_limits(context: RunContext, execution: ExecutionSpec) -> RunContext:
    if execution.memory_bytes is not None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.memory_bytes")
    if execution.timeout_seconds is None:
        return context
    try:
        deadline = datetime.now(timezone.utc) + timedelta(seconds=execution.timeout_seconds)
    except OverflowError as cause:
        raise ConfigError("execution.timeout_seconds", "representable_deadline_required") from cause
    if context.deadline is not None:
        deadline = min(deadline, context.deadline)
    return context.model_copy(update={"deadline": deadline})
