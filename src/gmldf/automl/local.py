"""Local native forecasting trainer composed from the existing bounded phases."""

from pydantic import ValidationError

from gmldf.automl.assessment import assess_forecast, publish_assessment
from gmldf.automl.base import TrainingFailure
from gmldf.automl.candidates.profiles import FORECAST_PROFILES
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.forecast_data import validate_forecast_spec
from gmldf.automl.forecasting import _require_univariate_mae
from gmldf.automl.refit import refit_forecast
from gmldf.automl.search import SearchFailed, SearchResult, SearchStopped, search_forecasts
from gmldf.automl.workers import (
    TrainingBudget,
    TrainingFailed,
    TrainingStopped,
    require_worker_support,
)
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import DatasetRef, RunContext, TrainingResult


def _failure(
    cause: Exception,
    selection: SearchResult | None = None,
    completed: TrainingResult | None = None,
) -> TrainingFailure:
    if isinstance(cause, (TrainingStopped, TrainingFailed)) and cause.evaluated_result is not None:
        completed = cause.evaluated_result
    if isinstance(cause, (SearchFailed, SearchStopped)):
        trials = cause.result.candidates
    elif completed is not None:
        trials = completed.candidates
    elif selection is not None:
        trials = selection.candidates
    else:
        trials = ()
    return TrainingFailure(
        public_error(cause),
        completed=completed,
        trials=trials,
        cancelled=isinstance(cause, TrainingStopped) and cause.reason == "cancelled",
    )


class LocalForecastTrainer:
    capabilities = tuple(FORECAST_PROFILES.values())

    def _prepare(self, spec: MLSpec, context: RunContext) -> tuple[MLSpec, TrainingBudget]:
        try:
            spec = MLSpec.model_validate(spec.model_dump())
        except (ValidationError, AttributeError, TypeError) as cause:
            raise ConfigError("ml", "invalid_ml_spec") from cause
        budget = TrainingBudget(context, spec.tuning.timeout_seconds)
        budget.check()
        resolve_search(spec)
        registry = CapabilityRegistry(self.capabilities)
        for index, algorithm in enumerate(spec.algorithms):
            registry.require(
                CapabilityRequest(
                    operation="fit",
                    engine="pandas",
                    profile="local",
                    task=spec.task,
                    algorithm=algorithm.name,
                ),
                allowed=context.allowed_capabilities,
                path=f"ml.algorithms.{index}.name",
            )
            if (
                algorithm.name == "prophet"
                and spec.tuning.seed is not None
                and not 0 <= spec.tuning.seed < 2**32
            ):
                raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
        _require_univariate_mae(spec)
        validate_forecast_spec(spec)
        require_worker_support(budget)
        return spec, budget

    def validate(self, spec: MLSpec, context: RunContext) -> None:
        try:
            self._prepare(spec, context)
        except TrainingStopped as cause:
            raise _failure(cause) from cause

    def train(self, dataset: DatasetRef, spec: MLSpec, context: RunContext) -> TrainingResult:
        selection, evaluated = None, None
        try:
            if dataset.engine != "pandas":
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
            if context.artifact_saver is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.artifact_saver")
            spec, budget = self._prepare(spec, context)
            selection = search_forecasts(dataset, spec, context, budget=budget)
            if selection.winner is None:
                raise FrameworkError("EXECUTION_FAILED", path="ml.algorithms")
            assessment = assess_forecast(dataset, spec, selection, context, budget=budget)
            evaluated = publish_assessment(assessment, selection, context, budget=budget)
            return refit_forecast(dataset, spec, evaluated, context, budget=budget)
        except TrainingFailure:
            raise
        except Exception as cause:
            raise _failure(cause, selection, evaluated) from cause
