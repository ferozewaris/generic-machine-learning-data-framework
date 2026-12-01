"""Explicit random regression holdouts and finite numeric assessment."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from gmldf.automl.splits import CVData, CVSpec, is_cv, split_cv_data, validate_cv_spec
from gmldf.core.config import ConfigError, MLSpec, Spec, validate_ml_intent
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef
from gmldf.processing.preprocessing import FeatureSpec

ALGORITHMS = {
    "pyspark.linear_regression",
    "xgboost.regressor",
    "sklearn.dummy_regressor",
    "sklearn.ridge",
}


class RandomSplitSpec(Spec):
    method: Literal["random_holdout"]
    validation_fraction: Annotated[float, Field(gt=0, lt=1)]
    test_fraction: Annotated[float, Field(gt=0, lt=1)]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]

    @model_validator(mode="after")
    def nonempty_training(self):
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("positive_training_fraction_required")
        return self


@dataclass(frozen=True)
class RegressionData:
    train: DatasetRef
    validation: DatasetRef
    test: DatasetRef
    target: str
    split_id: str


def validate_regression_spec(spec: MLSpec) -> RandomSplitSpec | CVSpec:
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except (ValueError, AttributeError) as cause:
        raise ConfigError("ml", "valid_ml_spec_required") from cause
    validate_ml_intent(spec)
    if spec.task != "regression":
        raise ConfigError("ml.task", "regression_required")
    if (
        not spec.target
        or not spec.features
        or len(set(spec.features)) != len(spec.features)
        or spec.target in spec.features
    ):
        raise ConfigError("ml.features", "explicit_distinct_features_and_target_required")
    if not is_cv(spec) and (
        spec.group_columns or spec.time_column or spec.frequency or spec.horizon
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.split")
    for index, algorithm in enumerate(spec.algorithms):
        if algorithm.name not in ALGORITHMS:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"ml.algorithms.{index}.name")
    try:
        return validate_cv_spec(spec) if is_cv(spec) else RandomSplitSpec.model_validate(spec.split)
    except ValidationError as cause:
        raise ConfigError("ml.split", "explicit_random_holdout_required") from cause


def regression_features(spec: MLSpec) -> FeatureSpec:
    try:
        if "features" in spec.preprocessing:
            raise ValueError("features_are_declared_by_ml_intent")
        return FeatureSpec.model_validate({"features": spec.features, **spec.preprocessing})
    except (ValueError, TypeError) as cause:
        raise ConfigError("ml.preprocessing", "explicit_complete_feature_roles_required") from cause


def numeric_target(dataset: DatasetRef, target: str):
    if dataset.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    import pandas as pd

    try:
        frame = dataset.handle
        columns = {column.name: column for column in dataset.columns}
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or frame.columns.to_list() != list(columns)
            or dataset.row_count is not None
            and dataset.row_count != len(frame)
        ):
            raise ValueError("matching_nonempty_frame_required")
        values = frame[target]
        if (
            columns[target].dtype not in {"int64", "float64"}
            or not (
                pd.api.types.is_integer_dtype(values.dtype)
                or pd.api.types.is_float_dtype(values.dtype)
            )
            or values.isna().any()
            or not values.map(math.isfinite).all()
        ):
            raise ValueError("finite_numeric_targets_required")
        if (
            pd.api.types.is_integer_dtype(values.dtype)
            and not values.map(lambda value: int(float(value)) == int(value)).all()
        ):
            raise ValueError("exact_real_targets_required")
        return values.to_numpy(dtype="float64", copy=True)
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.target") from cause


def split_regression_data(dataset: DatasetRef, spec: MLSpec) -> RegressionData | CVData:
    split = validate_regression_spec(spec)
    if is_cv(spec):
        return split_cv_data(dataset, spec)
    values = numeric_target(dataset, spec.target)
    import numpy as np
    from sklearn.model_selection import train_test_split

    try:
        if (
            not set(spec.features) <= set(dataset.handle.columns)
            or spec.evaluation.metric == "mape"
            and (values == 0).any()
        ):
            raise ValueError("compatible_features_and_metric_required")
        positions = np.arange(len(values))
        train_validation, test = train_test_split(
            positions, test_size=split.test_fraction, random_state=split.seed
        )
        train, validation = train_test_split(
            train_validation,
            test_size=split.validation_fraction / (1 - split.test_fraction),
            random_state=split.seed,
        )
        parts = []
        for indices in (train, validation, test):
            selected = dataset.handle.iloc[indices].copy(deep=True)
            parts.append(
                dataset.model_copy(update={"row_count": len(selected)}).with_handle(selected)
            )
        identity = {
            "dataset": dataset.id,
            "source_version": dataset.source_version,
            "split": split.model_dump(),
            "positions": [part.tolist() for part in (train, validation, test)],
        }
        split_id = (
            "sha256:"
            + hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        return RegressionData(*parts, spec.target, split_id)
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.split") from cause


def regression_score(actual, predicted, *, metric) -> float:
    import numpy as np
    from sklearn import metrics

    try:
        actual, predicted = (
            np.asarray(actual, dtype="float64"),
            np.asarray(predicted, dtype="float64"),
        )
        if (
            actual.ndim != 1
            or not len(actual)
            or predicted.shape != actual.shape
            or not np.isfinite(actual).all()
            or not np.isfinite(predicted).all()
        ):
            raise ValueError("matching_finite_numeric_arrays_required")
        if (
            metric == "mape"
            and (actual == 0).any()
            or metric == "r2"
            and (len(actual) < 2 or np.unique(actual).size < 2)
        ):
            raise ValueError("defined_metric_required")
        functions = {
            "mae": metrics.mean_absolute_error,
            "mse": metrics.mean_squared_error,
            "rmse": metrics.root_mean_squared_error,
            "mape": metrics.mean_absolute_percentage_error,
        }
        score = float(
            metrics.r2_score(actual, predicted, force_finite=False)
            if metric == "r2"
            else functions[metric](actual, predicted)
        )
        if not math.isfinite(score):
            raise ValueError("finite_score_required")
        return score
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.evaluation.metric") from cause
