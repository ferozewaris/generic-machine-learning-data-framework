"""Explicit mean-baseline and Ridge regression with fold-fitted feature pipelines."""

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated

from pydantic import Field, ValidationError

from gmldf.automl.regression import numeric_target
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.preprocessing import (
    SKLEARN_DEPENDENCIES,
    FeatureSpec,
    FittedPreprocessor,
    fit_preprocessor,
)


class RidgeParams(Spec):
    alpha: Annotated[float, Field(gt=0)] = 1.0
    max_iter: Annotated[int, Field(ge=1, le=10000)] = 1000
    tol: Annotated[float, Field(gt=0)] = 0.0001


PARAMETERS = {"sklearn.dummy_regressor": Spec, "sklearn.ridge": RidgeParams}
CAPABILITIES = tuple(
    Capability(
        id="pandas_" + algorithm.removeprefix("sklearn."),
        operation="fit",
        engine="pandas",
        profile="local",
        task="regression",
        algorithm=algorithm,
        status="verified",
        dependencies=SKLEARN_DEPENDENCIES,
        install_extra="sklearn",
    )
    for algorithm in PARAMETERS
)


@dataclass(frozen=True)
class RegressorModel:
    algorithm: str
    parameters: dict
    preprocessing: FittedPreprocessor
    fit_rows: int
    _estimator: object = field(repr=False)
    fit_cutoff: datetime | None = None
    fit_time_column: str | None = None

    def predict(self, dataset: DatasetRef):
        import numpy as np

        try:
            result = np.asarray(
                self._estimator.predict(self.preprocessing.transform(dataset)), dtype="float64"
            )
            if result.shape != (len(dataset.handle),) or not np.isfinite(result).all():
                raise ValueError("finite_matching_predictions_required")
            return result
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause


def fit_regressor(
    training: DatasetRef,
    *,
    target: str,
    features: FeatureSpec,
    algorithm: str,
    parameters: dict,
    context: RunContext,
) -> RegressorModel:
    CapabilityRegistry(CAPABILITIES).require(
        CapabilityRequest(
            operation="fit",
            engine="pandas",
            profile="local",
            task="regression",
            algorithm=algorithm,
        ),
        allowed=context.allowed_capabilities,
        path="ml.algorithms",
    )
    try:
        parameters = PARAMETERS[algorithm].model_validate(parameters).model_dump(mode="json")
    except (ValidationError, TypeError) as cause:
        raise ConfigError("ml.algorithms.parameters", "invalid_regressor_parameters") from cause
    values = numeric_target(training, target)
    if target in features.features:
        raise ConfigError("ml.features", "target_cannot_be_feature")
    preprocessing = fit_preprocessor(training, features, context)
    matrix = preprocessing.transform(training)
    from sklearn.dummy import DummyRegressor
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Ridge

    estimator = (
        DummyRegressor(strategy="mean")
        if algorithm == "sklearn.dummy_regressor"
        else Ridge(solver="lsqr", **parameters)
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(matrix, values)
        model = RegressorModel(
            algorithm, parameters, preprocessing, len(training.handle), estimator
        )
        model.predict(training)
        return model
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.fit") from cause
