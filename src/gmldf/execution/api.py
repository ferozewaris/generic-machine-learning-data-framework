"""Public current-host invocation; provider and workflow path shared with the CLI."""

from collections.abc import Mapping
from pathlib import Path

from gmldf.core.config import WorkflowSpec
from gmldf.core.types import RunResult
from gmldf.execution.context import HostContext


def run(
    config: Mapping[str, object] | WorkflowSpec | str | Path,
    *,
    context: HostContext | None = None,
) -> RunResult:
    from gmldf.execution.local import invoke

    return invoke(config, HostContext() if context is None else context)
