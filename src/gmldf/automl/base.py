"""Provider-owned training contracts; validation performs no data access or fitting."""

from typing import Protocol

from gmldf.core.capabilities import Capability
from gmldf.core.config import MLSpec
from gmldf.core.types import DatasetRef, RunContext, TrainingResult


class Trainer(Protocol):
    capabilities: tuple[Capability, ...]

    def validate(self, spec: MLSpec, context: RunContext) -> None: ...

    def train(self, dataset: DatasetRef, spec: MLSpec, context: RunContext) -> TrainingResult: ...
