"""Sequential dependency coordination through provider-owned contracts."""

from datetime import datetime, timezone
from graphlib import TopologicalSorter
from time import monotonic
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from gmldf.automl.base import TrainingFailure, publication_failure
from gmldf.core.config import METRIC_DIRECTIONS, WorkflowSpec, training_output_name, validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.events import RunEvents
from gmldf.core.limits import apply_limits
from gmldf.core.secrets import public_error
from gmldf.core.types import (
    ArtifactRef,
    CandidateRecord,
    DatasetRef,
    ModelResolution,
    PredictionResult,
    RunContext,
    RunResult,
    SourceVersionMap,
    StageRecord,
    TrackingReport,
    TrainingResult,
    WriteReceipt,
)
from gmldf.data_io.base import WriteFailure
from gmldf.model_lifecycle.base import SaveFailure
from gmldf.workflow.providers import ProviderSet


def run(config: WorkflowSpec, context: RunContext, providers: ProviderSet) -> RunResult:
    config = validate_config(config.model_dump(exclude_unset=True))
    transfer = (
        config.ml.input_transfer
        if config.ml is not None and config.ml.input_transfer.enabled
        else None
    )
    training_engine = transfer.target_engine if transfer is not None else config.engine
    transferred = None
    started = datetime.now(timezone.utc)
    context = apply_limits(context, config.execution)
    try:
        providers.validate(config, context)
    except TrainingFailure as cause:
        if (
            (cause.cancelled is not True and cause.error.code != "RESOURCE_LIMIT")
            or cause.completed is not None
            or cause.trials
            or cause.artifact_writes
        ):
            raise
        finished = datetime.now(timezone.utc)
        return RunResult(
            identity=context.identity,
            status="cancelled" if cause.cancelled else "failed",
            reason="cancelled" if cause.cancelled else "failed",
            errors=[] if cause.cancelled else [cause.error],
            started_at=started,
            finished_at=finished,
            stages=[
                StageRecord(
                    stage_id="preflight",
                    status="cancelled" if cause.cancelled else "failed",
                    error=None if cause.cancelled else cause.error,
                    started_at=started,
                    finished_at=finished,
                )
            ],
        )
    datasets, stages, writes, errors = {}, [], [], []
    source_versions = {}
    events = RunEvents(context, engine=config.engine, profile=config.execution.profile)
    if events.enabled:
        context = context.model_copy(update={"event_recorder": events})
    run_clock = monotonic()
    total = len(config.sources) + len(config.steps) + len(config.outputs)
    total += int(transfer is not None) + int(config.tracking is not None)
    total += 3 if config.kind == "infer" else 1 if config.kind == "train" else 0

    def emit(stage_id, event, **details):
        try:
            events.emit(stage_id, event, **details)
        except FrameworkError as cause:
            if cause.error not in errors:
                errors.append(cause.error)

    emit("run", "started", kind="run", progress_completed=0, progress_total=max(total, 1))
    ready = set()
    training, trials, artifacts, cancelled = None, [], [], False
    artifact_writes = []
    reference, predictor, model_resolution = None, None, None
    algorithms = {algorithm.name for algorithm in config.ml.algorithms} if config.ml else set()

    def cancellation_requested():
        requested = context.cancelled() if context.cancelled is not None else False
        if type(requested) is not bool:
            raise FrameworkError("EXECUTION_FAILED", path="context.cancelled")
        if (
            not requested
            and context.deadline is not None
            and datetime.now(timezone.utc) >= context.deadline
        ):
            raise FrameworkError("RESOURCE_LIMIT", path="context.deadline")
        return requested

    def execute(stage_id, dependencies, action, accept):
        nonlocal cancelled
        if cancelled or events.failure or any(name not in ready for name in dependencies):
            stages.append(
                StageRecord(
                    stage_id=stage_id, status="skipped", finished_at=datetime.now(timezone.utc)
                )
            )
            emit(stage_id, "skipped", duration_seconds=0.0)
            return
        stage_start = datetime.now(timezone.utc)
        stage_clock = monotonic()
        write_count = len(writes)
        error = None
        try:
            events.emit(stage_id, "started")
            cancelled = cancellation_requested()
            if not cancelled:
                value = action()
                accept(value)
                cancelled = cancellation_requested()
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

        stage = stages[-1]
        for written in writes[write_count:]:
            emit(
                stage_id,
                "committed" if written.commit_status == "committed" else "failed",
                kind="output",
                output_id=written.output_id,
                commit_status=written.commit_status,
                duration_seconds=monotonic() - stage_clock,
                error=None
                if written.commit_status == "committed"
                else FrameworkError("OUTPUT_INCOMPLETE").error,
            )
        emit(
            stage_id,
            stage.status,
            error=stage.error,
            duration_seconds=monotonic() - stage_clock,
            progress_completed=len(stages),
            progress_total=max(total, 1),
            dataset_versions={name: dataset.source_version for name, dataset in datasets.items()},
        )

    def store(value, name):
        if not isinstance(value, DatasetRef) or value.id != name or value.engine != config.engine:
            raise FrameworkError("DATA_INVALID", path="dataset")
        datasets[name] = value
        ready.add(name)

    def retain_source(value, name):
        if not isinstance(value, DatasetRef):
            raise FrameworkError("DATA_INVALID", path="dataset")
        try:
            version = TypeAdapter(SourceVersionMap).validate_python(
                {name: value.source_version}, strict=True
            )
        except ValidationError as cause:
            raise FrameworkError("DATA_INVALID", path="dataset.source_version") from cause
        store(value.model_copy(update={"source_version": version[name]}), name)
        source_versions.update(version)

    def retain_reference(value):
        nonlocal reference, model_resolution
        try:
            value = ArtifactRef.model_validate_json(value.model_dump_json(warnings=False))
        except (AttributeError, TypeError, ValueError) as cause:
            raise FrameworkError("DATA_INVALID", path="model.reference") from cause
        if value.kind != "model" or urlsplit(value.uri).scheme == "memory":
            raise FrameworkError("DATA_INVALID", path="model.reference")
        reference = value
        if config.registry is not None:
            model_resolution = ModelResolution(requested_uri=config.model.uri, model=value)
        artifacts.append(value)
        ready.add("model.resolved")

    def retain_predictor(value):
        nonlocal predictor
        if getattr(value, "model", None) != reference or any(
            not callable(getattr(value, method, None))
            for method in ("validate_features", "predict")
        ):
            raise FrameworkError("DATA_INVALID", path="model.predictor")
        predictor = value
        ready.add("model.loaded")

    if config.kind == "infer":
        execute(
            "model_resolve",
            [],
            lambda: providers.lifecycle.resolve(config.model.uri, context),
            retain_reference,
        )
        execute(
            "model_load",
            ["model.resolved"],
            lambda: providers.lifecycle.load(reference, context),
            retain_predictor,
        )

    for index, source in enumerate(config.sources):
        execute(
            f"source_{index}",
            ["model.loaded"] if config.kind == "infer" else [],
            lambda: providers.readers[source.connector].read(source, context),
            lambda value: retain_source(value, source.id),
        )
    steps = {step.id: (index, step) for index, step in enumerate(config.steps)}
    for name in TopologicalSorter({step.id: step.inputs for step in config.steps}).static_order():
        if name not in steps:
            continue
        index, step = steps[name]
        execute(
            f"step_{index}",
            step.inputs,
            lambda: providers.processing.transform(
                {name: datasets[name] for name in step.inputs}
                if len(step.inputs) > 1
                else datasets[step.inputs[0]],
                [step],
                context,
            ),
            lambda value: store(value, step.id),
        )

    def save(result, ctx):
        failure = None
        try:
            reference = providers.lifecycle.save(result, ctx)
        except SaveFailure as cause:
            try:
                failure = SaveFailure(cause.receipt, cause.reference)
            except (AttributeError, TypeError, ValueError) as invalid:
                raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from invalid
            reference = failure.reference
            if reference is None:
                artifact_writes.append(failure.receipt)
                raise failure from cause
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
        if failure is not None:
            artifact_writes.append(failure.receipt)
            raise publication_failure(result, failure) from failure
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
            or value.predictions.engine != training_engine
            or value.assessment.metric != config.ml.evaluation.metric
            or value.assessment.greater_is_better != METRIC_DIRECTIONS[config.ml.evaluation.metric]
            or any(record.algorithm not in algorithms for record in value.candidates)
            or (complete and (value.refit_model is not None) != config.ml.refit_on_all_data)
        ):
            raise FrameworkError("DATA_INVALID", path="ml.result")
        training, trials = value, value.candidates
        if complete:
            if artifact_writes:
                raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle")
            datasets[training_output_name(config.ml)] = value.predictions
            ready.add(training_output_name(config.ml))

    def train():
        nonlocal trials, cancelled
        training_context = context.model_copy(update={"artifact_saver": save})
        try:
            return providers.trainer.train(
                transferred if transfer is not None else datasets[config.input_dataset],
                config.ml,
                training_context,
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

    def retain_transfer(value):
        nonlocal transferred
        source = datasets[config.input_dataset]
        if (
            not isinstance(value, DatasetRef)
            or value.engine != training_engine
            or value.id != source.id
            or value.columns != source.columns
            or value.source_version != source.source_version
            or value.materialization != "memory"
        ):
            raise FrameworkError("DATA_INVALID", path="ml.input_transfer")
        transferred = value
        ready.add("ml.transferred")

    if transfer is not None:
        execute(
            "input_transfer",
            [config.input_dataset],
            lambda: providers.transfer.transfer(datasets[config.input_dataset], transfer, context),
            retain_transfer,
        )

    if config.kind == "train":
        execute(
            "training",
            ["ml.transferred"] if transfer is not None else [config.input_dataset],
            train,
            lambda value: retain_training(value, complete=True),
        )

    def retain_predictions(value):
        try:
            metadata = PredictionResult.model_validate_json(value.model_dump_json(warnings=False))
        except (AttributeError, TypeError, ValueError) as cause:
            raise FrameworkError("DATA_INVALID", path="model.predictions") from cause
        if metadata.model != reference or metadata.predictions.engine != config.engine:
            raise FrameworkError("DATA_INVALID", path="model.predictions")
        datasets["ml.predictions"] = metadata.predictions.with_handle(value.predictions.handle)
        ready.add("ml.predictions")

    if config.kind == "infer":
        execute(
            "prediction",
            [config.input_dataset, "model.loaded"],
            lambda: predictor.predict(predictor.validate_features(datasets[config.input_dataset])),
            retain_predictions,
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
            return providers.writer_for(output).write(datasets[output.dataset], output, context)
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
    if events.failure is not None and events.failure not in errors:
        errors.append(events.failure)

    def finish(tracking=None):
        return RunResult(
            identity=context.identity,
            status="failed" if errors else "cancelled" if cancelled else "succeeded",
            reason="failed" if errors else "cancelled" if cancelled else "completed",
            started_at=started,
            finished_at=datetime.now(timezone.utc),
            stages=stages,
            source_versions=source_versions,
            writes=writes,
            errors=errors,
            artifact_writes=artifact_writes,
            training=training,
            trials=trials,
            artifacts=artifacts,
            tracking=tracking,
            model_resolution=model_resolution,
        )

    tracking = None
    if config.tracking is not None:

        def track():
            nonlocal tracking
            try:
                value = providers.tracker.track(
                    finish(), metric=config.ml.evaluation.metric, context=context
                )
                if not isinstance(value, TrackingReport):
                    raise FrameworkError("DATA_INVALID", path="tracking")
                tracking = TrackingReport.model_validate_json(value.model_dump_json())
                if tracking.status == "failed" or (
                    config.tracking.mode == "required" and tracking.status != "succeeded"
                ):
                    raise FrameworkError("EXECUTION_FAILED", path="tracking")
            except Exception as cause:
                tracking = TrackingReport(status="failed", error=public_error(cause))
                raise

        execute("tracking", [], track, lambda value: None)
    status = "failed" if errors else "cancelled" if cancelled else "succeeded"
    emit(
        "run",
        status,
        kind="run",
        error=errors[0] if errors else None,
        duration_seconds=monotonic() - run_clock,
        progress_completed=len(stages),
        progress_total=max(total, 1),
    )
    return finish(tracking)
