"""Two explicit sklearn classifiers with a fold-fitted, reusable feature pipeline."""

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated

from pydantic import Field, ValidationError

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


class LogisticParams(Spec):
    C: Annotated[float, Field(gt=0)] = 1.0
    max_iter: Annotated[int, Field(ge=1, le=10000)] = 200
    tol: Annotated[float, Field(gt=0)] = 0.0001


PARAMETERS = {"sklearn.dummy_classifier": Spec, "sklearn.logistic_regression": LogisticParams}
CAPABILITIES = tuple(
    Capability(
        id="pandas_" + algorithm.removeprefix("sklearn."),
        operation="fit",
        engine="pandas",
        profile="local",
        task="classification",
        algorithm=algorithm,
        status="verified",
        dependencies=SKLEARN_DEPENDENCIES,
        install_extra="sklearn",
    )
    for algorithm in PARAMETERS
)


@dataclass(frozen=True)
class ClassifierModel:
    algorithm: str
    parameters: dict
    preprocessing: FittedPreprocessor
    classes: tuple[str | int, ...]
    fit_rows: int
    _estimator: object = field(repr=False)
    fit_cutoff: datetime | None = None
    fit_time_column: str | None = None

    def predict(self, dataset: DatasetRef):
        try:
            return self._estimator.predict(self.preprocessing.transform(dataset))
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause

    def predict_proba(self, dataset: DatasetRef):
        import numpy as np

        try:
            result = self._estimator.predict_proba(self.preprocessing.transform(dataset))
            if (
                result.shape != (len(dataset.handle), len(self.classes))
                or not np.isfinite(result).all()
                or (result < 0).any()
                or (result > 1).any()
                or not np.allclose(result.sum(axis=1), 1.0, rtol=1e-7, atol=1e-12)
            ):
                raise ValueError("normalized_finite_probabilities_required")
            return result
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.probabilities") from cause


def fit_classifier(
    training: DatasetRef,
    *,
    target: str,
    features: FeatureSpec,
    algorithm: str,
    parameters: dict,
    context: RunContext,
) -> ClassifierModel:
    CapabilityRegistry(CAPABILITIES).require(
        CapabilityRequest(
            operation="fit",
            engine="pandas",
            profile="local",
            task="classification",
            algorithm=algorithm,
        ),
        allowed=context.allowed_capabilities,
        path="ml.algorithms",
    )
    try:
        parameters = PARAMETERS[algorithm].model_validate(parameters).model_dump(mode="json")
    except (ValidationError, TypeError) as cause:
        raise ConfigError("ml.algorithms.parameters", "invalid_classifier_parameters") from cause
    if training.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    import pandas as pd
    from sklearn.dummy import DummyClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    frame = training.handle
    try:
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or frame.columns.tolist() != [c.name for c in training.columns]
            or target in features.features
        ):
            raise ValueError("matching_training_frame_and_distinct_target_required")
        values = frame[target].to_list()
        if (
            frame[target].isna().any()
            or type(values[0]) not in {str, int}
            or any(type(value) is not type(values[0]) for value in values)
        ):
            raise ValueError("homogeneous_discrete_labels_required")
        classes = tuple(sorted(set(values)))
        if len(classes) < 2:
            raise ValueError("multiple_training_classes_required")
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.target") from cause
    preprocessing = fit_preprocessor(training, features, context)
    matrix = preprocessing.transform(training)
    estimator = (
        DummyClassifier(strategy="prior")
        if algorithm == "sklearn.dummy_classifier"
        else LogisticRegression(solver="lbfgs", **parameters)
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(matrix, values)
        if tuple(estimator.classes_.tolist()) != classes:
            raise ValueError("matching_fitted_class_order_required")
        return ClassifierModel(algorithm, parameters, preprocessing, classes, len(frame), estimator)
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.fit") from cause
