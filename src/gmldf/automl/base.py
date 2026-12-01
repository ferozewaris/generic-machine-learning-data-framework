"""Provider-owned training contracts; validation performs no data access or fitting."""

from collections.abc import Sequence
from typing import Protocol

from gmldf.core.artifacts import SaveFailure
from gmldf.core.capabilities import Capability
from gmldf.core.config import MLSpec
from gmldf.core.errors import ErrorInfo, FrameworkError
from gmldf.core.types import CandidateRecord, DatasetRef, RunContext, TrainingResult, WriteReceipt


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
        artifact_writes: Sequence[WriteReceipt] = (),
    ):
        self.completed = completed
        self.trials = tuple(trials)
        self.cancelled = cancelled
        self.artifact_writes = tuple(artifact_writes)
        super().__init__(**error.model_dump(exclude={"message"}))


def publication_failure(
    result: TrainingResult, failure: SaveFailure, *, previous: TrainingResult | None = None
) -> TrainingFailure:
    try:
        failure = SaveFailure(failure.receipt, failure.reference)
        completed = (
            result.with_model_reference(failure.reference) if failure.reference else previous
        )
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
    return TrainingFailure(
        failure.error,
        completed=completed,
        trials=result.candidates,
        artifact_writes=(failure.receipt,),
    )


def publish_result(result, context, previous=None):
    try:
        return result.with_model_reference(context.artifact_saver(result, context))
    except SaveFailure as cause:
        raise publication_failure(result, cause, previous=previous) from cause
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
