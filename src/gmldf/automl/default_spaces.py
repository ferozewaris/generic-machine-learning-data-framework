"""Offline, versioned finite domains for explicitly listed candidate profiles."""

import copy
import math
from itertools import product

from pydantic import ValidationError

from gmldf.automl.candidates.arima import ArimaParams
from gmldf.automl.candidates.prophet import ProphetParams
from gmldf.automl.candidates.sklearn_classification import LogisticParams
from gmldf.automl.candidates.sklearn_clustering import KMeansParams
from gmldf.automl.candidates.sklearn_regression import RidgeParams
from gmldf.automl.candidates.spark_ml import LinearParams
from gmldf.automl.candidates.xgboost import XGBoostParams
from gmldf.automl.classification import validate_classification_spec
from gmldf.automl.clustering import validate_clustering_spec
from gmldf.automl.regression import validate_regression_spec
from gmldf.core.config import ConfigError, MLSpec, Spec, validate_ml_intent
from gmldf.core.errors import FrameworkError
from gmldf.core.types import SearchDomain

_DEFAULTS = {
    "prophet": {
        "growth": ["linear"],
        "n_changepoints": [25],
        "changepoint_range": [0.8],
        "changepoint_prior_scale": [0.01, 0.05, 0.1],
        "seasonality_prior_scale": [10.0],
        "seasonality_mode": ["additive"],
        "yearly_seasonality": [0],
        "weekly_seasonality": [0],
        "daily_seasonality": [0],
        "maxiter": [1000],
    },
    "naive.last": {},
    "sklearn.kmeans": {
        "n_clusters": [2, 3, 4, 5],
        "n_init": [10],
        "max_iter": [300],
        "tol": [0.0001],
    },
    "sklearn.dummy_classifier": {},
    "sklearn.dummy_regressor": {},
    "sklearn.ridge": {"alpha": [0.1, 1.0, 10.0], "max_iter": [1000], "tol": [0.0001]},
    "sklearn.logistic_regression": {"C": [0.1, 1.0, 10.0], "max_iter": [200], "tol": [0.0001]},
    "statsmodels.arima": {
        "order": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]],
        "trend": ["n"],
        "enforce_stationarity": [True],
        "enforce_invertibility": [True],
        "maxiter": [100],
    },
}
_PARAMETER_MODELS = {
    "prophet": ProphetParams,
    "naive.last": Spec,
    "sklearn.kmeans": KMeansParams,
    "statsmodels.arima": ArimaParams,
    "sklearn.dummy_classifier": Spec,
    "sklearn.dummy_regressor": Spec,
    "sklearn.ridge": RidgeParams,
    "sklearn.logistic_regression": LogisticParams,
}
for _variant in ("classifier", "regressor"):
    _DEFAULTS[f"xgboost.{_variant}"] = {
        "n_estimators": [100],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
        "min_child_weight": [1.0],
        "reg_lambda": [1.0],
    }
    _PARAMETER_MODELS[f"xgboost.{_variant}"] = XGBoostParams

for _variant in ("logistic_regression", "linear_regression"):
    _DEFAULTS[f"pyspark.{_variant}"] = {
        "regParam": [0.01, 0.1, 1.0],
        "elasticNetParam": [0.0],
        "maxIter": [100],
        "tol": [1e-6],
    }
    _PARAMETER_MODELS[f"pyspark.{_variant}"] = LinearParams


def resolve_search(spec: MLSpec, *, engine: str = "pandas") -> list[SearchDomain]:
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except ValidationError as cause:
        raise ConfigError("ml", "invalid_ml_spec") from cause
    validate_ml_intent(spec)
    if engine == "spark":
        from gmldf.automl.spark_data import validate_spark_spec

        validate_spark_spec(spec)
    elif engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.engine")
    elif spec.task == "classification":
        validate_classification_spec(spec)
    elif spec.task == "clustering":
        validate_clustering_spec(spec)
    elif spec.task == "regression":
        validate_regression_spec(spec)
    else:
        if spec.task != "forecasting":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.task")
        if spec.evaluation.metric != "mae":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.evaluation.metric")
        if spec.evaluation.greater_is_better not in {None, False}:
            raise ConfigError("ml.evaluation.greater_is_better", "mae_must_be_minimized")
    resolved = []
    for index, algorithm in enumerate(spec.algorithms):
        path = f"ml.algorithms.{index}"
        if algorithm.name not in _DEFAULTS or (
            spec.task == "forecasting"
            and algorithm.name not in {"naive.last", "statsmodels.arima", "prophet"}
        ):
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"{path}.name")
        domain = copy.deepcopy(_DEFAULTS[algorithm.name])
        overrides = algorithm.search_space or {}
        if (set(algorithm.parameters) | set(overrides)) - set(domain):
            raise ConfigError(path, "unknown_parameter")
        if set(algorithm.parameters) & set(overrides):
            raise ConfigError(path, "fixed_parameter_cannot_also_be_searched")
        domain.update(copy.deepcopy(overrides))
        domain.update({key: [copy.deepcopy(value)] for key, value in algorithm.parameters.items()})
        for key, values in domain.items():
            if not isinstance(values, list) or not 1 <= len(values) <= 128:
                raise ConfigError(f"{path}.search_space.{key}", "finite_choice_list_required")
            if any(value in values[:offset] for offset, value in enumerate(values)):
                raise ConfigError(f"{path}.search_space.{key}", "duplicate_choices")
        if math.prod(len(values) for values in domain.values()) > 4096:
            raise ConfigError(f"{path}.search_space", "domain_product_exceeds_4096")
        for values in product(*domain.values()):
            try:
                _PARAMETER_MODELS[algorithm.name].model_validate(
                    dict(zip(domain, values, strict=True))
                )
            except ValidationError as cause:
                raise ConfigError(path, "invalid_candidate_domain") from cause
        resolved.append(
            SearchDomain(
                algorithm=algorithm.name, defaults_version=f"{algorithm.name}.v1", domain=domain
            )
        )
    return resolved
