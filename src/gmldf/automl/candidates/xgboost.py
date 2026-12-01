"""Explicit local CPU XGBoost boosters with fold-fitted features and label mapping."""

import sys
from dataclasses import dataclass, field
from datetime import datetime
from importlib import import_module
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

DISTRIBUTION = "xgboost-cpu" if sys.platform == "linux" else "xgboost"
DEPENDENCIES = {**SKLEARN_DEPENDENCIES, DISTRIBUTION: "3.2.0"}


class XGBoostParams(Spec):
    n_estimators: Annotated[int, Field(ge=1, le=10000)] = 100
    max_depth: Annotated[int, Field(ge=1, le=32)] = 3
    learning_rate: Annotated[float, Field(gt=0, le=1)] = 0.1
    subsample: Annotated[float, Field(gt=0, le=1)] = 1.0
    colsample_bytree: Annotated[float, Field(gt=0, le=1)] = 1.0
    min_child_weight: Annotated[float, Field(ge=0)] = 1.0
    reg_lambda: Annotated[float, Field(ge=0)] = 1.0


CAPABILITIES = tuple(
    Capability(
        id=f"pandas_xgboost_{variant}",
        operation="fit",
        engine="pandas",
        profile="local",
        task=task,
        algorithm=f"xgboost.{variant}",
        status="verified",
        dependencies=DEPENDENCIES,
        install_extra="xgboost",
    )
    for task, variant in (("classification", "classifier"), ("regression", "regressor"))
)


def native_xgboost():
    try:
        sdk = import_module("xgboost")
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="dependencies.xgboost_native") from cause
    except Exception as cause:
        raise FrameworkError(
            "CAPABILITY_UNSUPPORTED", path="dependencies.xgboost_native"
        ) from cause
    if sdk.collective.get_world_size() != 1:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.xgboost_distributed")
    return sdk


@dataclass(frozen=True)
class XGBoostModel:
    task: str
    algorithm: str
    parameters: dict
    preprocessing: FittedPreprocessor
    classes: tuple[str | int, ...]
    fit_rows: int
    seed: int | None
    _booster: object = field(repr=False)
    fit_cutoff: datetime | None = None
    fit_time_column: str | None = None

    def _raw(self, dataset):
        import numpy as np

        sdk = native_xgboost()
        matrix = self.preprocessing.transform(dataset)
        try:
            if not len(dataset.handle):
                raise ValueError("nonempty_features_required")
            values = np.asarray(
                self._booster.predict(sdk.DMatrix(matrix, nthread=1)), dtype="float64"
            )
            if values.shape[0] != len(dataset.handle) or not np.isfinite(values).all():
                raise ValueError("finite_matching_predictions_required")
            return values
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause

    def predict_proba(self, dataset):
        import numpy as np

        if self.task != "classification":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.probabilities")
        values = self._raw(dataset)
        if len(self.classes) == 2:
            values = np.column_stack([1.0 - values, values])
        totals = values.sum(axis=1)
        if (
            values.shape != (len(dataset.handle), len(self.classes))
            or (values < 0).any()
            or (values > 1).any()
            or not np.allclose(totals, 1.0, rtol=1e-6, atol=1e-8)
        ):
            raise FrameworkError("DATA_INVALID", path="model.probabilities")
        # Native softmax is float32; normalize only already-valid rounding residuals.
        return values / totals[:, None]

    def predict(self, dataset):
        import numpy as np

        if self.task == "classification":
            return np.asarray(self.classes)[self.predict_proba(dataset).argmax(axis=1)]
        values = self._raw(dataset)
        if values.shape != (len(dataset.handle),):
            raise FrameworkError("DATA_INVALID", path="model.predict")
        return values


def fit_xgboost(
    training: DatasetRef,
    *,
    task: str,
    algorithm: str,
    target: str,
    features: FeatureSpec,
    parameters: dict,
    seed: int | None,
    context: RunContext,
) -> XGBoostModel:
    CapabilityRegistry(CAPABILITIES).require(
        CapabilityRequest(
            operation="fit", engine=training.engine, profile="local", task=task, algorithm=algorithm
        ),
        allowed=context.allowed_capabilities,
        path="ml.algorithms",
    )
    try:
        parameters = XGBoostParams.model_validate(parameters).model_dump(mode="json")
    except (ValidationError, TypeError) as cause:
        raise ConfigError("ml.algorithms.parameters", "invalid_xgboost_parameters") from cause
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
    if target in features.features:
        raise ConfigError("ml.features", "target_cannot_be_feature")
    import numpy as np
    import pandas as pd

    frame = training.handle
    try:
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or frame.columns.to_list() != [c.name for c in training.columns]
            or training.row_count is not None
            and training.row_count != len(frame)
        ):
            raise ValueError("matching_nonempty_training_frame_required")
        if task == "classification":
            values = frame[target].to_list()
            if (
                frame[target].isna().any()
                or type(values[0]) not in {str, int}
                or any(type(v) is not type(values[0]) for v in values)
            ):
                raise ValueError("homogeneous_discrete_labels_required")
            classes = tuple(sorted(set(values)))
            if len(classes) < 2:
                raise ValueError("multiple_training_classes_required")
            labels = np.searchsorted(np.asarray(classes), np.asarray(values))
            objective = "binary:logistic" if len(classes) == 2 else "multi:softprob"
        else:
            classes, labels, objective = (), numeric_target(training, target), "reg:squarederror"
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.target") from cause
    sdk = native_xgboost()
    preprocessing = fit_preprocessor(training, features, context)
    matrix = preprocessing.transform(training)
    native = {name: value for name, value in parameters.items() if name != "n_estimators"}
    native.update(
        objective=objective,
        tree_method="hist",
        device="cpu",
        nthread=1,
        booster="gbtree",
        seed=seed if seed is not None else 0,
        validate_parameters=True,
    )
    if len(classes) > 2:
        native["num_class"] = len(classes)
    try:
        booster = sdk.train(
            native,
            sdk.DMatrix(matrix, label=labels, nthread=1),
            num_boost_round=parameters["n_estimators"],
        )
        return XGBoostModel(
            task, algorithm, parameters, preprocessing, classes, len(frame), seed, booster
        )
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.fit") from cause
