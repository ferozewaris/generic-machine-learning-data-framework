"""Bounded, typed event delivery; observers never receive data records or credentials."""

import hashlib
import inspect
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime, timezone

from gmldf.core.config import MAX_CONFIG_BYTES, Engine, Name
from gmldf.core.errors import ErrorInfo, FrameworkError
from gmldf.core.types import RunContext, RunEvent, RunIdentity


class RunEvents:
    def __init__(self, context: RunContext, *, engine: Engine, profile: Name):
        self._context, self._engine, self._profile = context, engine, profile
        self._callback = context.event_recorder
        for callback in (self._callback, getattr(self._callback, "__call__", None)):
            if any(
                predicate(callback)
                for predicate in (
                    inspect.iscoroutinefunction,
                    inspect.isasyncgenfunction,
                    inspect.isgeneratorfunction,
                )
            ):
                raise FrameworkError("EXECUTION_FAILED", path="context.event_recorder")
        self.failure: ErrorInfo | None = None

    @property
    def enabled(self) -> bool:
        return self._callback is not None

    def __call__(self, event: RunEvent) -> None:
        if not self.enabled or self.failure is not None:
            return
        try:
            content = event.model_dump_json(warnings=False)
            if len(content.encode("utf-8")) > MAX_CONFIG_BYTES:
                raise ValueError("bounded_event_required")
            snapshot = RunEvent.model_validate_json(content)
            if (
                snapshot.identity != RunIdentity.model_validate(self._context.identity)
                or snapshot.entry_point != self._context.entry_point
            ):
                raise ValueError("bound_event_provenance_required")
            result = self._callback(snapshot)
            if inspect.isawaitable(result) or isinstance(result, (Iterator, AsyncIterator)):
                if (
                    inspect.iscoroutine(result)
                    and inspect.getcoroutinestate(result) == inspect.CORO_CREATED
                ):
                    result.close()
                elif (
                    inspect.isgenerator(result)
                    and inspect.getgeneratorstate(result) == inspect.GEN_CREATED
                ):
                    result.close()
                raise TypeError("synchronous_event_recorder_required")
        except Exception as cause:
            error = FrameworkError("EXECUTION_FAILED", path="context.event_recorder")
            self.failure = error.error
            raise error from cause

    def emit(
        self,
        stage_id: Name,
        event: str,
        *,
        dataset_versions: Mapping[str, str | None] | None = None,
        **details,
    ) -> RunEvent | None:
        if not self.enabled or self.failure is not None:
            return None
        try:
            versions = {
                name: "sha256:" + hashlib.sha256(version.encode("utf-8")).hexdigest()
                if version is not None
                else None
                for name, version in (dataset_versions or {}).items()
            }
            record = RunEvent(
                identity=self._context.identity,
                entry_point=self._context.entry_point,
                engine=self._engine,
                runtime_profile=self._profile,
                stage_id=stage_id,
                event=event,
                timestamp=datetime.now(timezone.utc),
                dataset_versions=versions,
                **details,
            )
        except Exception as cause:
            error = FrameworkError("EXECUTION_FAILED", path="context.event_recorder")
            self.failure = error.error
            raise error from cause
        self(record)
        return record
