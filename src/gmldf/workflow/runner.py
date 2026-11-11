"""Sequential dependency coordination through provider-owned contracts."""

from datetime import datetime, timezone
from graphlib import TopologicalSorter
from urllib.parse import urlsplit

from pydantic import ValidationError

from gmldf.automl.base import TrainingFailure
from gmldf.core.config import METRIC_DIRECTIONS, WorkflowSpec, validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import (
    ArtifactRef,
    CandidateRecord,
    DatasetRef,
    RunContext,
    RunResult,
    StageRecord,
    TrainingResult,
    WriteReceipt,
)
from gmldf.data_io.base import WriteFailure
from gmldf.workflow.providers import ProviderSet


def run(config: WorkflowSpec, context: RunContext, providers: ProviderSet) -> RunResult:
    config = validate_config(config.model_dump(exclude_unset=True))
    if config.kind not in {"data", "train"}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="kind")
    if config.ml is not None and config.ml.input_transfer.enabled:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.input_transfer")
    providers.validate(config, context)
    started = datetime.now(timezone.utc)
    datasets, stages, writes, errors = {}, [], [], []
    training, trials, artifacts, cancelled = None, [], [], False
    algorithms = {algorithm.name for algorithm in config.ml.algorithms} if config.ml else set()

    def execute(stage_id, dependencies, action, accept):
        if cancelled or any(name not in datasets for name in dependencies):
            stages.append(
                StageRecord(
                    stage_id=stage_id, status="skipped", finished_at=datetime.now(timezone.utc)
                )
            )
            return
        stage_start = datetime.now(timezone.utc)
        error = None
        try:
            value = action()
            accept(value)
        except Exception as cause:
            if not cancelled:
                error = public_error(cause).model_copy(update={"stage_id": stage_id})
                errors.append(error)
        stages.append(
            StageRecord(
                stage_id=stage_id,
                status="cancelled" if cancelled else "failed" if error else "succeeded",
                started_at=stage_start,
                finished_at=datetime.now(timezone.utc),
                error=error,
            )
        )

    def store(value, name):
        if not isinstance(value, DatasetRef) or value.id != name or value.engine != config.engine:
            raise FrameworkError("DATA_INVALID", path="dataset")
        datasets[name] = value

    for index, source in enumerate(config.sources):
        execute(
            f"source_{index}",
            [],
            lambda: providers.readers[source.connector].read(source, context),
            lambda value: store(value, source.id),
        )
    steps = {step.id: (index, step) for index, step in enumerate(config.steps)}
    for name in TopologicalSorter({step.id: step.inputs for step in config.steps}).static_order():
        if name not in steps:
            continue
        index, step = steps[name]
        execute(
            f"step_{index}",
            step.inputs,
            lambda: providers.processing.transform(datasets[step.inputs[0]], [step], context),
            lambda value: store(value, step.id),
        )

    def save(result, ctx):
        reference = providers.lifecycle.save(result, ctx)
        try:
            reference = ArtifactRef.model_validate_json(reference.model_dump_json(warnings=False))
        except (AttributeError, ValidationError, ValueError) as cause:
            raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
        if (
            not isinstance(reference, ArtifactRef)
            or reference.kind != "model"
            or reference.producing_run_id != context.identity.run_id
            or urlsplit(reference.uri).scheme == "memory"
        ):
            raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle")
        if reference not in artifacts:
            artifacts.append(reference)
        return reference

    def retain_training(value, *, complete):
        nonlocal training, trials
        if not isinstance(value, TrainingResult):
            raise FrameworkError("DATA_INVALID", path="ml.result")
        try:
            TrainingResult.model_validate_json(value.model_dump_json(warnings=False))
        except (ValidationError, ValueError) as cause:
            raise FrameworkError("DATA_INVALID", path="ml.result") from cause
        references = [value.evaluated_model] + ([value.refit_model] if value.refit_model else [])
        if (
            any(reference not in artifacts for reference in references)
            or value.predictions.engine != config.engine
            or value.assessment.metric != config.ml.evaluation.metric
            or value.assessment.greater_is_better != METRIC_DIRECTIONS[config.ml.evaluation.metric]
            or any(record.algorithm not in algorithms for record in value.candidates)
            or (complete and (value.refit_model is not None) != config.ml.refit_on_all_data)
        ):
            raise FrameworkError("DATA_INVALID", path="ml.result")
        training, trials = value, value.candidates
        if complete:
            datasets["ml.test_predictions"] = value.predictions

    def train():
        nonlocal trials, cancelled
        training_context = context.model_copy(update={"artifact_saver": save})
        try:
            return providers.trainer.train(
                datasets[config.input_dataset], config.ml, training_context
            )
        except TrainingFailure as cause:
            try:
                if type(cause.cancelled) is not bool:
                    raise ValueError("boolean_required")
                failure_trials = [
                    CandidateRecord.model_validate_json(record.model_dump_json(warnings=False))
                    for record in cause.trials
                ]
                if any(record.algorithm not in algorithms for record in failure_trials):
                    raise ValueError("listed_algorithm_required")
            except (AttributeError, TypeError, ValidationError, ValueError) as invalid:
                raise FrameworkError("DATA_INVALID", path="ml.result") from invalid
            if cause.completed is not None:
                retain_training(cause.completed, complete=False)
                if failure_trials != trials:
                    raise FrameworkError("DATA_INVALID", path="ml.result") from cause
            trials = failure_trials
            cancelled = cause.cancelled
            raise

    if config.kind == "train":
        execute(
            "training",
            [config.input_dataset],
            train,
            lambda value: retain_training(value, complete=True),
        )

    def record_receipt(value, output):
        if (
            not isinstance(value, WriteReceipt)
            or value.output_id != output.id
            or value.mode != output.mode
        ):
            raise FrameworkError("OUTPUT_INCOMPLETE", path="outputs")
        writes.append(value)

    def receipt(value, output):
        record_receipt(value, output)
        if value.commit_status != "committed":
            raise FrameworkError(
                "OUTPUT_INCOMPLETE", path="outputs", retry_safety=value.retry_safety
            )

    def write(output):
        try:
            return providers.writers[output.connector].write(
                datasets[output.dataset], output, context
            )
        except WriteFailure as cause:
            record_receipt(cause.receipt, output)
            raise

    for index, output in enumerate(config.outputs):
        execute(
            f"output_{index}",
            [output.dataset],
            lambda: write(output),
            lambda value: receipt(value, output),
        )
    return RunResult(
        identity=context.identity,
        status="failed" if errors else "cancelled" if cancelled else "succeeded",
        reason="failed" if errors else "cancelled" if cancelled else "completed",
        started_at=started,
        finished_at=datetime.now(timezone.utc),
        stages=stages,
        writes=writes,
        errors=errors,
        training=training,
        trials=trials,
        artifacts=artifacts,
    )
