"""Finite local forecast search; worker termination is added separately in T018."""

from dataclasses import dataclass, replace
from itertools import product
from time import monotonic
from typing import Literal

from pydantic import ValidationError

from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import split_forecast_data
from gmldf.automl.forecasting import (
    ARIMA,
    NAIVE_LAST,
    ForecastEvaluation,
    _require_univariate_mae,
    _split_identity,
    evaluate_arima,
    evaluate_naive,
)
from gmldf.automl.selection import select_winner
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import CandidateRecord, DatasetRef, RunContext, SearchDomain


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[CandidateRecord, ...]
    resolved_search: tuple[SearchDomain, ...]
    winner: ForecastEvaluation | None
    stop_reason: Literal["exhausted", "trial_limit", "deadline"]


def search_forecasts(dataset: DatasetRef, spec: MLSpec, context: RunContext) -> SearchResult:
    started = monotonic()
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except ValidationError as cause:
        raise ConfigError("ml", "invalid_ml_spec") from cause
    resolved = resolve_search(spec)
    registry = CapabilityRegistry([NAIVE_LAST, ARIMA])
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
    split_id = _split_identity(dataset, spec, split_forecast_data(dataset, spec))
    records = []
    winner = None
    reason = "exhausted"
    evaluators = {"naive.last": evaluate_naive, "statsmodels.arima": evaluate_arima}
    for domain in resolved:
        for values in product(*domain.domain.values()):
            if len(records) >= spec.tuning.max_trials:
                reason = "trial_limit"
                break
            if monotonic() - started >= spec.tuning.timeout_seconds:
                reason = "deadline"
                break
            parameters = dict(zip(domain.domain, values, strict=True))
            trial_spec = MLSpec.model_validate(
                {
                    **spec.model_dump(),
                    "algorithms": [{"name": domain.algorithm, "parameters": parameters}],
                }
            )
            trial_id = f"trial_{len(records)}"
            trial_started = monotonic()
            try:
                evaluation = evaluators[domain.algorithm](dataset, trial_spec, context)
            except FrameworkError as cause:
                if cause.error.code != "EXECUTION_FAILED":
                    raise
                record = CandidateRecord(
                    trial_id=trial_id,
                    algorithm=domain.algorithm,
                    defaults_version=domain.defaults_version,
                    parameters=parameters,
                    status="failed",
                    error=cause.error,
                    seed=spec.tuning.seed,
                    fit_count=1,
                    split_id=split_id,
                    duration_seconds=monotonic() - trial_started,
                )
            else:
                record = CandidateRecord.model_validate(
                    {
                        **evaluation.record.model_dump(),
                        "trial_id": trial_id,
                        "defaults_version": domain.defaults_version,
                        "duration_seconds": monotonic() - trial_started,
                    }
                )
                evaluation = replace(evaluation, record=record)
                if (
                    winner is None
                    or select_winner([winner.record, record], greater_is_better=False) is record
                ):
                    winner = evaluation
            records.append(record)
        if reason != "exhausted":
            break
    return SearchResult(
        candidates=tuple(records),
        resolved_search=tuple(resolved),
        winner=winner,
        stop_reason=reason,
    )
