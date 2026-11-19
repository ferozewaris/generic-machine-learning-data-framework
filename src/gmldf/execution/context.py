"""Caller-owned host resources and invocation settings; no platform job client."""

import signal
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from gmldf.core.config import ConfigError, Engine
from gmldf.core.errors import FrameworkError
from gmldf.core.policy import Policy
from gmldf.core.types import RunContext, RunEvent


@dataclass(frozen=True)
class HostContext:
    run_id: str = field(default_factory=lambda: "run_" + uuid4().hex)
    output_dir: Path = Path("runs")
    base_dir: Path = field(default_factory=Path.cwd)
    profile: str | None = None
    trusted_artifact_roots: tuple[Path, ...] = ()
    allow_pickle: bool = False
    engine_session: object | None = field(default=None, repr=False, compare=False)
    session_engine: Engine | None = None
    credential_resolver: Callable[[str], str] | None = field(default=None, repr=False)
    cancelled: Callable[[], bool] | None = field(default=None, repr=False)
    event_recorder: Callable[[RunEvent], None] | None = field(default=None, repr=False)
    deadline: datetime | None = None
    allowed_capabilities: tuple[str, ...] | None = None
    policy: Policy = field(default_factory=Policy)

    def __post_init__(self):
        if not isinstance(self.base_dir, Path) or not isinstance(self.output_dir, Path):
            raise ConfigError("context", "paths_required")
        if type(self.allow_pickle) is not bool:
            raise ConfigError("allow_pickle", "boolean_required")
        if not isinstance(self.trusted_artifact_roots, (list, tuple)) or any(
            not isinstance(root, Path) for root in self.trusted_artifact_roots
        ):
            raise ConfigError("trusted_artifact_roots", "path_sequence_required")
        object.__setattr__(self, "trusted_artifact_roots", tuple(self.trusted_artifact_roots))
        if self.allowed_capabilities is not None:
            if not isinstance(self.allowed_capabilities, (list, tuple)):
                raise ConfigError("context.allowed_capabilities", "sequence_required")
            object.__setattr__(self, "allowed_capabilities", tuple(self.allowed_capabilities))


def bind_context(context: RunContext, host: HostContext, *, engine: Engine) -> RunContext:
    if (host.engine_session is not None and host.session_engine != engine) or (
        host.engine_session is None and host.session_engine is not None
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.engine_session")
    values = context.model_dump()
    values.update(
        engine_session=host.engine_session,
        credential_resolver=host.credential_resolver,
        cancelled=host.cancelled,
        event_recorder=host.event_recorder,
        deadline=host.deadline,
    )
    if host.allowed_capabilities is not None:
        values["allowed_capabilities"] = list(host.allowed_capabilities)
    try:
        return RunContext.model_validate(values)
    except ValidationError as cause:
        raise ConfigError("context", "invalid_host_context") from cause


@contextmanager
def process_cancellation():
    """CLI-only signal bridge; Python callers retain their own signal policy."""
    requested = False

    def request(signum, frame):
        nonlocal requested
        requested = True

    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request)
        yield lambda: requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
