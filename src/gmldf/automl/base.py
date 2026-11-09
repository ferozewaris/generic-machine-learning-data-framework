"""Provider-owned training contracts; validation performs no data access or fitting."""

from collections.abc import Sequence
from typing import Protocol

from gmldf.core.capabilities import Capability
from gmldf.core.config import MLSpec
from gmldf.core.errors import ErrorInfo, FrameworkError
from gmldf.core.types import CandidateRecord, DatasetRef, RunContext, TrainingResult


class Trainer(Protocol):
    capabilities: tuple[Capability, ...]

    def validate(self, spec: MLSpec, context: RunContext) -> None: ...

    def train(self, dataset: DatasetRef, spec: MLSpec, context: RunContext) -> TrainingResult: ...


class TrainingFailure(FrameworkError):
    """Provider failure with known evidence; cancelled means owned work has stopped."""

    def __init__(
        self,
        error: ErrorInfo,
        *,
        completed: TrainingResult | None = None,
        trials: Sequence[CandidateRecord] = (),
        cancelled: bool = False,
    ):
        self.completed = completed
        self.trials = tuple(trials)
        self.cancelled = cancelled
        super().__init__(**error.model_dump(exclude={"message"}))
