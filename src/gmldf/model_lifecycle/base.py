"""Model-save provider contract, independent of serializers and native backends."""

from typing import Protocol

from gmldf.core.capabilities import Capability
from gmldf.core.types import ArtifactRef, RunContext, TrainingResult


class ModelLifecycle(Protocol):
    capabilities: tuple[Capability, ...]

    def validate_save(self, context: RunContext) -> None: ...

    def save(self, result: TrainingResult, context: RunContext) -> ArtifactRef: ...
