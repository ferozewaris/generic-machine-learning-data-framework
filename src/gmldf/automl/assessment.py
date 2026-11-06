"""Refit a validation winner, then assess its untouched test window."""

import math
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic

from pydantic import ValidationError

from gmldf.automl.candidates.arima import ArimaModel, fit_arima
from gmldf.automl.candidates.naive import NaiveModel, fit_naive
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import split_forecast_data
from gmldf.automl.forecasting import (
    ARIMA,
    NAIVE_LAST,
    _require_univariate_mae,
    _split_identity,
    _validated_candidate_spec,
)
from gmldf.automl.search import SearchResult
from gmldf.automl.selection import select_winner
from gmldf.automl.workers import TrainingBudget, require_worker_support, run_in_worker
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import CandidateRecord, ColumnSpec, DatasetRef, FitData, RunContext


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

    actual = split.test[split.target]
    if not actual.map(lambda value: not isinstance(value, int) or int(float(value)) == value).all():
        raise FrameworkError("DATA_INVALID", path="ml.target")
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
    if not predictions["timestamp"].eq(split.test[split.time_column].reset_index(drop=True)).all():
        raise FrameworkError("EXECUTION_FAILED", path="ml.horizon")
    try:
        score = math.fsum(
            abs(float(value) - float(prediction))
            for value, prediction in zip(actual, predictions["prediction"], strict=True)
        ) / len(actual)
        if not math.isfinite(score):
            raise ValueError("finite_score_required")
    except (ValueError, OverflowError) as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.evaluation.metric") from cause
    return ForecastAssessment(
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
        predictions=DatasetRef(
            id="test_predictions",
            engine="pandas",
            materialization="memory",
            row_count=len(predictions),
            columns=[
                ColumnSpec(name="timestamp", dtype="timestamp", nullable=False),
                ColumnSpec(name="prediction", dtype="float64", nullable=False),
            ],
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(predictions),
        feature_signature=[ColumnSpec(name=split.time_column, dtype="timestamp", nullable=False)],
        test_score=score,
        metric="mae",
        greater_is_better=False,
        fit_count=1,
        duration_seconds=0.0,
    )
