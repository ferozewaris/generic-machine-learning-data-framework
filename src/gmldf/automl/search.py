"""Finite local forecast search under one enforceable worker budget."""

from dataclasses import dataclass, replace
from itertools import product
from math import prod
from time import monotonic
from typing import Literal

from pydantic import ValidationError

from gmldf.automl.candidates.profiles import FORECAST_PROFILES
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import split_forecast_data
from gmldf.automl.forecasting import (
    ForecastEvaluation,
    _require_univariate_mae,
    _split_identity,
    evaluate_arima,
    evaluate_naive,
    evaluate_prophet,
)
from gmldf.automl.selection import select_winner
from gmldf.automl.workers import (
    TrainingBudget,
    TrainingStopped,
    require_worker_support,
    run_in_worker,
)
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.events import RunEvents
from gmldf.core.types import CandidateRecord, DatasetRef, RunContext, SearchDomain


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[CandidateRecord, ...]
    resolved_search: tuple[SearchDomain, ...]
    winner: ForecastEvaluation | None
    stop_reason: Literal["exhausted", "trial_limit", "deadline", "cancelled", "failed"]


class SearchStopped(TrainingStopped):
    def __init__(self, cause: TrainingStopped, result: SearchResult):
        super().__init__(cause.reason)
        self.result = result
        self.worker_pid = cause.worker_pid
        self.worker_exitcode = cause.worker_exitcode


class SearchFailed(FrameworkError):
    def __init__(self, cause: FrameworkError, result: SearchResult):
        super().__init__(**cause.error.model_dump(exclude={"message"}))
        self.result = result


def search_forecasts(
    dataset: DatasetRef, spec: MLSpec, context: RunContext, *, budget: TrainingBudget | None = None
) -> SearchResult:
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except ValidationError as cause:
        raise ConfigError("ml", "invalid_ml_spec") from cause
    if budget is None:
        budget = TrainingBudget(context, spec.tuning.timeout_seconds)
    else:
        budget.require_binding(context, spec.tuning.timeout_seconds)
    resolved, records = [], []
    winner = None
    reason = "exhausted"
    events = RunEvents(context, engine=dataset.engine, profile="local")
    try:
        budget.check()
        resolved = resolve_search(spec)
        total = min(
            spec.tuning.max_trials, sum(prod(len(v) for v in d.domain.values()) for d in resolved)
        )

        def trial_event(event, *, record=None):
            events.emit(
                "training",
                event,
                kind="trial",
                trial_id=trial_id,
                algorithm=domain.algorithm,
                metric=spec.evaluation.metric,
                score=record.validation_score if record else None,
                error=record.error if record else None,
                duration_seconds=monotonic() - trial_started,
                progress_completed=len(records),
                progress_total=total,
                dataset_versions={dataset.id: dataset.source_version},
            )

        registry = CapabilityRegistry(FORECAST_PROFILES.values())
        for index, algorithm in enumerate(spec.algorithms):
            registry.require(
                CapabilityRequest(
                    operation="fit",
                    engine=dataset.engine,
                    profile="local",
                    task=spec.task,
                    algorithm=algorithm.name,
                ),
                allowed=context.allowed_capabilities,
                path=f"ml.algorithms.{index}.name",
            )
        _require_univariate_mae(spec)
        require_worker_support(budget)
        split_id = _split_identity(dataset, spec, split_forecast_data(dataset, spec))
        budget.check()
        worker_context = context.model_copy(
            update={
                "engine_session": None,
                "credential_resolver": None,
                "cancelled": None,
                "event_recorder": None,
                "artifact_saver": None,
            }
        )
        evaluators = {
            "naive.last": evaluate_naive,
            "statsmodels.arima": evaluate_arima,
            "prophet": evaluate_prophet,
        }
        for domain in resolved:
            for values in product(*domain.domain.values()):
                if len(records) >= spec.tuning.max_trials:
                    reason = "trial_limit"
                    break
                budget.check()
                parameters = dict(zip(domain.domain, values, strict=True))
                trial_spec = MLSpec.model_validate(
                    {
                        **spec.model_dump(),
                        "algorithms": [{"name": domain.algorithm, "parameters": parameters}],
                    }
                )
                trial_id = f"trial_{len(records)}"
                trial_started = monotonic()
                trial_event("started")
                try:
                    evaluation = run_in_worker(
                        evaluators[domain.algorithm],
                        dataset,
                        trial_spec,
                        worker_context,
                        budget=budget,
                    )
                except FrameworkError as cause:
                    known_fit = cause.error.code == "EXECUTION_FAILED" and cause.error.path in {
                        "ml.algorithms",
                        "ml.horizon",
                        "ml.evaluation.metric",
                    }
                    record = CandidateRecord(
                        trial_id=trial_id,
                        algorithm=domain.algorithm,
                        defaults_version=domain.defaults_version,
                        parameters=parameters,
                        status="failed",
                        error=cause.error,
                        seed=spec.tuning.seed,
                        fit_count=1 if known_fit else None,
                        split_id=split_id,
                        duration_seconds=monotonic() - trial_started,
                    )
                    records.append(record)
                    trial_event("failed", record=record)
                    if (
                        cause.error.code != "EXECUTION_FAILED"
                        or cause.error.path == "ml.cancellation"
                    ):
                        raise
                else:
                    record = CandidateRecord.model_validate(
                        {
                            **evaluation.record.model_dump(),
                            "trial_id": trial_id,
                            "defaults_version": domain.defaults_version,
                            "duration_seconds": monotonic() - trial_started,
                        }
                    )
                    records.append(record)
                    trial_event("succeeded", record=record)
                    evaluation = replace(evaluation, record=record)
                    if (
                        winner is None
                        or select_winner([winner.record, record], greater_is_better=False) is record
                    ):
                        winner = evaluation
            if reason != "exhausted":
                break
        budget.check()
    except TrainingStopped as cause:
        result = SearchResult(
            candidates=tuple(records),
            resolved_search=tuple(resolved),
            winner=winner,
            stop_reason=cause.reason,
        )
        raise SearchStopped(cause, result) from cause
    except FrameworkError as cause:
        result = SearchResult(
            candidates=tuple(records),
            resolved_search=tuple(resolved),
            winner=winner,
            stop_reason="failed",
        )
        raise SearchFailed(cause, result) from cause
    return SearchResult(
        candidates=tuple(records),
        resolved_search=tuple(resolved),
        winner=winner,
        stop_reason=reason,
    )
