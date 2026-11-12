"""Optional selected-configuration full-data refit within the original training budget."""

from functools import partial
from time import monotonic
from urllib.parse import urlsplit

from pydantic import ValidationError

from gmldf.automl.base import TrainingFailure, publication_failure
from gmldf.automl.candidates.arima import fit_arima
from gmldf.automl.candidates.naive import fit_naive
from gmldf.automl.candidates.persistence import serialize_pipeline
from gmldf.automl.candidates.profiles import ARIMA, NAIVE_LAST
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import split_forecast_data
from gmldf.automl.forecasting import (
    _require_exact_targets,
    _require_univariate_mae,
    _split_identity,
    _validated_candidate_spec,
)
from gmldf.automl.selection import select_winner
from gmldf.automl.workers import (
    TrainingBudget,
    TrainingFailed,
    TrainingStopped,
    require_worker_support,
    run_in_worker,
)
from gmldf.core.artifacts import SaveFailure
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import (
    ArtifactRef,
    ColumnSpec,
    DatasetRef,
    FitData,
    RunContext,
    TrainingResult,
)


def refit_forecast(
    dataset: DatasetRef,
    spec: MLSpec,
    evaluated: TrainingResult,
    context: RunContext,
    *,
    budget: TrainingBudget,
) -> TrainingResult:
    started = monotonic()
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except ValidationError as cause:
        raise ConfigError("ml", "invalid_ml_spec") from cause
    budget.require_binding(context, spec.tuning.timeout_seconds)
    try:
        metadata = TrainingResult.model_validate_json(evaluated.model_dump_json())
        if (
            metadata.refit_model is not None
            or metadata.model.kind != "model"
            or metadata.model.producing_run_id != context.identity.run_id
            or urlsplit(metadata.model.uri).scheme == "memory"
        ):
            raise ValueError("published_evaluated_result_required")
    except (ValidationError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="ml.refit") from cause
    completed = evaluated
    try:
        budget.check()
        if not spec.refit_on_all_data:
            return evaluated
        if context.artifact_saver is None:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.artifact_saver")
        domains = resolve_search(spec)
        selected = select_winner(metadata.candidates, greater_is_better=False)
        domain = next(
            (item for item in domains if selected and item.algorithm == selected.algorithm), None
        )
        if (
            selected is None
            or domain is None
            or metadata.pipeline is None
            or metadata.pipeline.task != "forecasting"
            or metadata.pipeline.preprocessing
            or metadata.assessment.metric != spec.evaluation.metric
            or metadata.assessment.greater_is_better
            or metadata.pipeline.selected_trial_id != selected.trial_id
            or metadata.resolved_search != domains
            or len(metadata.candidates) > spec.tuning.max_trials
            or selected.defaults_version != domain.defaults_version
            or selected.seed != spec.tuning.seed
            or set(selected.parameters) != set(domain.domain)
            or any(
                selected.parameters[key] not in choices for key, choices in domain.domain.items()
            )
        ):
            raise ConfigError("ml.selection", "matching_selected_configuration_required")
        trial_spec = MLSpec.model_validate(
            {
                **spec.model_dump(),
                "algorithms": [{"name": selected.algorithm, "parameters": selected.parameters}],
            }
        )
        capability = NAIVE_LAST if selected.algorithm == "naive.last" else ARIMA
        _validated_candidate_spec(dataset, trial_spec, context, capability)
        _require_univariate_mae(spec)
        require_worker_support(budget)
        split = split_forecast_data(dataset, spec)
        if (
            selected.split_id != _split_identity(dataset, spec, split)
            or metadata.feature_signature
            != [ColumnSpec(name=split.time_column, dtype="timestamp", nullable=False)]
            or metadata.evaluated_fit
            != FitData(
                dataset_ids=[dataset.id],
                row_count=len(split.train) + len(split.validation),
                cutoff=split.validation[split.time_column].iloc[-1],
                source_versions={dataset.id: dataset.source_version}
                if dataset.source_version is not None
                else {},
            )
        ):
            raise ConfigError("ml.refit", "matching_evaluated_fit_required")
        result = run_in_worker(
            _fit_all_data,
            dataset.with_handle(None),
            split,
            selected,
            metadata,
            context.identity.run_id,
            budget=budget,
        )
        result = result.model_copy(
            update={
                "predictions": evaluated.predictions,
                "refit_duration_seconds": monotonic() - started,
            }
        )
        budget.check()
        try:
            completed = result.with_model_reference(context.artifact_saver(result, context))
        except SaveFailure as cause:
            raise publication_failure(result, cause, previous=evaluated) from cause
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
        budget.check()
        return completed
    except TrainingStopped as cause:
        cause.evaluated_result = completed
        raise
    except TrainingFailure:
        raise
    except FrameworkError as cause:
        raise TrainingFailed(cause, completed) from cause


def _fit_all_data(dataset, split, selected, evaluated, run_id) -> TrainingResult:
    import pandas as pd

    training = pd.concat([split.train, split.validation, split.test], ignore_index=True)
    _require_exact_targets(training[split.target])
    fit_candidate = (
        fit_naive
        if selected.algorithm == "naive.last"
        else partial(fit_arima, parameters=selected.parameters)
    )
    model = fit_candidate(
        training, time_column=split.time_column, target=split.target, frequency=split.frequency
    )
    capability = NAIVE_LAST if selected.algorithm == "naive.last" else ARIMA
    pipeline = serialize_pipeline(model, selected, capability.dependencies)
    reference = ArtifactRef(
        uri=f"memory://{run_id}/refit/{pipeline.checksum[7:]}",
        version=pipeline.checksum,
        kind="model",
        checksum=pipeline.checksum,
        producing_run_id=run_id,
    )
    return TrainingResult.model_validate(
        {
            **evaluated.model_dump(),
            "model": reference,
            "refit_model": reference,
            "pipeline": pipeline,
            "refit_fit": FitData(
                dataset_ids=[dataset.id],
                row_count=len(training),
                cutoff=model.cutoff,
                source_versions={dataset.id: dataset.source_version}
                if dataset.source_version is not None
                else {},
            ),
            "refit_fit_count": 1,
        }
    )
