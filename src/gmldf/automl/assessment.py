"""Refit a validation winner, then assess its untouched test window."""

import hashlib
import json
from dataclasses import dataclass, field, replace
from functools import partial
from time import monotonic

from pydantic import ValidationError

from gmldf.automl.base import publication_failure
from gmldf.automl.candidates.arima import ArimaModel, fit_arima
from gmldf.automl.candidates.naive import NaiveModel, fit_naive
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import split_forecast_data
from gmldf.automl.forecasting import (
    ARIMA,
    NAIVE_LAST,
    _forecast_mae,
    _prediction_reference,
    _require_exact_targets,
    _require_univariate_mae,
    _split_identity,
    _validated_candidate_spec,
)
from gmldf.automl.search import SearchResult
from gmldf.automl.selection import select_winner
from gmldf.automl.workers import TrainingBudget, require_worker_support, run_in_worker
from gmldf.core.artifacts import SaveFailure
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.types import (
    CandidateRecord,
    ColumnSpec,
    DatasetRef,
    FitData,
    PipelinePayload,
    RunContext,
    TrainingResult,
)


@dataclass(frozen=True)
class ForecastAssessment:
    selected: CandidateRecord
    model: NaiveModel | ArimaModel
    fit: FitData
    predictions: DatasetRef
    feature_signature: list[ColumnSpec]
    test_score: float
    metric: str
    greater_is_better: bool
    fit_count: int
    duration_seconds: float
    pipeline: PipelinePayload
    _binding: str = field(default="", repr=False)


def assess_forecast(
    dataset: DatasetRef,
    spec: MLSpec,
    selection: SearchResult,
    context: RunContext,
    *,
    budget: TrainingBudget,
) -> ForecastAssessment:
    started = monotonic()
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except ValidationError as cause:
        raise ConfigError("ml", "invalid_ml_spec") from cause
    budget.require_binding(context, spec.tuning.timeout_seconds)
    budget.check()
    domains = resolve_search(spec)
    selected = select_winner(selection.candidates, greater_is_better=False)
    if (
        selection.stop_reason not in {"exhausted", "trial_limit"}
        or len(selection.candidates) > spec.tuning.max_trials
        or selection.winner is None
        or selected is None
        or selection.winner.record != selected
        or tuple(domains) != selection.resolved_search
    ):
        raise ConfigError("ml.selection", "completed_matching_selection_required")
    domain = next((item for item in domains if item.algorithm == selected.algorithm), None)
    if (
        domain is None
        or selected.defaults_version != domain.defaults_version
        or selected.seed != spec.tuning.seed
        or set(selected.parameters) != set(domain.domain)
        or any(selected.parameters[key] not in choices for key, choices in domain.domain.items())
    ):
        raise ConfigError("ml.selection", "selected_parameters_outside_configured_domain")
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
    if selected.split_id != _split_identity(dataset, spec, split):
        raise ConfigError("ml.selection", "matching_split_required")
    result = run_in_worker(_assess_split, dataset.with_handle(None), split, selected, budget=budget)
    return replace(result, duration_seconds=monotonic() - started)


def _assess_split(dataset, split, selected) -> ForecastAssessment:
    import pandas as pd

    from gmldf.automl.candidates.persistence import serialize_pipeline

    actual = split.test[split.target]
    _require_exact_targets(actual)
    fit_candidate = (
        fit_naive
        if selected.algorithm == "naive.last"
        else partial(fit_arima, parameters=selected.parameters)
    )
    training = pd.concat([split.train, split.validation], ignore_index=True)
    model = fit_candidate(
        training, time_column=split.time_column, target=split.target, frequency=split.frequency
    )
    predictions = model.forecast(split.horizon)
    score = _forecast_mae(actual, predictions, split.test[split.time_column])
    capability = NAIVE_LAST if selected.algorithm == "naive.last" else ARIMA
    pipeline = serialize_pipeline(model, selected, capability.dependencies)
    result = ForecastAssessment(
        selected=selected,
        model=model,
        fit=FitData(
            dataset_ids=[dataset.id],
            row_count=len(training),
            cutoff=model.cutoff,
            source_versions={dataset.id: dataset.source_version}
            if dataset.source_version is not None
            else {},
        ),
        predictions=_prediction_reference(dataset, predictions, "test_predictions"),
        feature_signature=[ColumnSpec(name=split.time_column, dtype="timestamp", nullable=False)],
        test_score=score,
        metric="mae",
        greater_is_better=False,
        fit_count=1,
        duration_seconds=0.0,
        pipeline=pipeline,
    )
    return replace(result, _binding=_assessment_identity(result))


def publish_assessment(
    assessment: ForecastAssessment,
    selection: SearchResult,
    context: RunContext,
    *,
    budget: TrainingBudget,
) -> TrainingResult:
    from gmldf.automl.workers import TrainingFailed, TrainingStopped
    from gmldf.core.errors import FrameworkError

    budget.require_binding(context)
    budget.check()
    if context.artifact_saver is None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.artifact_saver")
    if (
        selection.stop_reason not in {"exhausted", "trial_limit"}
        or selection.winner is None
        or assessment.selected != selection.winner.record
        or select_winner(selection.candidates, greater_is_better=False) != assessment.selected
        or assessment.model.cutoff != assessment.fit.cutoff
        or assessment.feature_signature
        != [ColumnSpec(name=assessment.model.time_column, dtype="timestamp", nullable=False)]
    ):
        raise FrameworkError("DATA_INVALID", path="ml.assessment")
    result = run_in_worker(
        _prepare_training_result,
        assessment,
        selection.candidates,
        selection.resolved_search,
        context.identity.run_id,
        budget=budget,
    )
    budget.check()
    try:
        result = result.with_model_reference(context.artifact_saver(result, context))
    except SaveFailure as cause:
        raise publication_failure(result, cause) from cause
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
    try:
        budget.check()
    except TrainingStopped as cause:
        cause.evaluated_result = result
        raise
    except FrameworkError as cause:
        raise TrainingFailed(cause, result) from cause
    return result


def _assessment_identity(assessment: ForecastAssessment) -> str:
    frame = assessment.predictions.handle
    values = {
        "selected": assessment.selected.model_dump(mode="json"),
        "model": assessment.model.model_dump(mode="json"),
        "fit": assessment.fit.model_dump(mode="json"),
        "signature": [column.model_dump(mode="json") for column in assessment.feature_signature],
        "prediction_metadata": assessment.predictions.model_dump(mode="json"),
        "prediction_rows": [
            [time.isoformat(), float(value).hex()]
            for time, value in zip(frame["timestamp"], frame["prediction"], strict=True)
        ],
        "test_score": float(assessment.test_score).hex(),
        "metric": assessment.metric,
        "greater_is_better": assessment.greater_is_better,
        "fit_count": assessment.fit_count,
        "pipeline": assessment.pipeline.model_dump(mode="json"),
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _prepare_training_result(assessment, candidates, resolved_search, run_id) -> TrainingResult:
    from gmldf.core.errors import FrameworkError
    from gmldf.core.types import ArtifactRef, Assessment

    try:
        if assessment._binding != _assessment_identity(assessment):
            raise ValueError("assessment_evidence_changed")
        payload = assessment.pipeline.with_content(assessment.pipeline.content)
        predictions = assessment.model.forecast(assessment.predictions.row_count)
        if not predictions.equals(assessment.predictions.handle):
            raise ValueError("assessment_predictions_changed")
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.assessment") from cause
    reference = ArtifactRef(
        uri=f"memory://{run_id}/evaluated/{payload.checksum[7:]}",
        version=payload.checksum,
        kind="model",
        checksum=payload.checksum,
        producing_run_id=run_id,
    )
    return TrainingResult(
        evaluated_model=reference,
        model=reference,
        assessment=Assessment(
            model=reference,
            metric=assessment.metric,
            greater_is_better=assessment.greater_is_better,
            validation_score=assessment.selected.validation_score,
            test_score=assessment.test_score,
        ),
        candidates=list(candidates),
        resolved_search=list(resolved_search),
        feature_signature=assessment.feature_signature,
        evaluated_fit=assessment.fit,
        predictions=assessment.predictions.with_handle(predictions),
        pipeline=payload,
        assessment_fit_count=assessment.fit_count,
        assessment_duration_seconds=assessment.duration_seconds,
    )
