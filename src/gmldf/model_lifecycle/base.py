"""Lifecycle provider contracts, independent of serializers and native backends."""

from typing import Protocol

from gmldf.core.artifacts import SaveFailure as SaveFailure
from gmldf.core.capabilities import Capability
from gmldf.core.config import ModelSpec
from gmldf.core.types import (
    ArtifactRef,
    DatasetRef,
    PredictionResult,
    RunContext,
    RunResult,
    TrackingReport,
    TrainingResult,
)


class LoadedModel(Protocol):
    model: ArtifactRef

    def validate_features(self, dataset: DatasetRef) -> DatasetRef: ...

    def predict(self, dataset: DatasetRef) -> PredictionResult: ...


class ModelLifecycle(Protocol):
    capabilities: tuple[Capability, ...]

    def validate_save(self, context: RunContext) -> None: ...

    def save(self, result: TrainingResult, context: RunContext) -> ArtifactRef: ...

    def validate_load(self, model: ModelSpec, context: RunContext) -> None: ...

    def resolve(self, uri: str, context: RunContext) -> ArtifactRef: ...

    def load(self, reference: ArtifactRef, context: RunContext) -> LoadedModel: ...


class ExperimentTracker(Protocol):
    capabilities: tuple[Capability, ...]

    def validate(self, context: RunContext) -> None: ...

    def track(self, result: RunResult, *, metric: str, context: RunContext) -> TrackingReport: ...
