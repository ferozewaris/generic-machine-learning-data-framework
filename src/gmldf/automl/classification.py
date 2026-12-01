"""Explicit stratified classification data, fold preprocessing and metric contracts."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from gmldf.automl.splits import CVData, CVSpec, is_cv, split_cv_data, validate_cv_spec
from gmldf.core.config import ConfigError, MLSpec, Spec, validate_ml_intent
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.preprocessing import FeatureSpec, fit_preprocessor

ALGORITHMS = {
    "pyspark.logistic_regression",
    "xgboost.classifier",
    "sklearn.dummy_classifier",
    "sklearn.logistic_regression",
}
BINARY_METRICS = {"f1", "precision", "recall", "roc_auc"}


class StratifiedSplitSpec(Spec):
    method: Literal["stratified_holdout"]
    validation_fraction: Annotated[float, Field(gt=0, lt=1)]
    test_fraction: Annotated[float, Field(gt=0, lt=1)]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    positive_label: str | int | None = None

    @model_validator(mode="after")
    def nonempty_training(self):
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("positive_training_fraction_required")
        return self


@dataclass(frozen=True)
class ClassificationData:
    train: DatasetRef
    validation: DatasetRef
    test: DatasetRef
    classes: tuple[str | int, ...]
    target: str
    positive_label: str | int | None
    split_id: str


def validate_classification_spec(spec: MLSpec) -> StratifiedSplitSpec | CVSpec:
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except (AttributeError, ValueError) as cause:
        raise ConfigError("ml", "valid_ml_spec_required") from cause
    validate_ml_intent(spec)
    if spec.task != "classification":
        raise ConfigError("ml.task", "classification_required")
    if not spec.target or not spec.features or len(set(spec.features)) != len(spec.features):
        raise ConfigError("ml.features", "explicit_unique_features_and_target_required")
    if spec.target in spec.features:
        raise ConfigError("ml.features", "target_cannot_be_feature")
    if not is_cv(spec) and (
        spec.group_columns or spec.time_column or spec.frequency or spec.horizon
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.split")
    for index, algorithm in enumerate(spec.algorithms):
        if algorithm.name not in ALGORITHMS:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"ml.algorithms.{index}.name")
    try:
        split = (
            validate_cv_spec(spec)
            if is_cv(spec)
            else StratifiedSplitSpec.model_validate(spec.split)
        )
    except ValidationError as cause:
        raise ConfigError("ml.split", "explicit_stratified_holdout_required") from cause
    if spec.evaluation.metric in BINARY_METRICS and split.positive_label is None:
        raise ConfigError("ml.split.positive_label", "explicit_binary_positive_label_required")
    return split


def split_classification_data(dataset: DatasetRef, spec: MLSpec) -> ClassificationData | CVData:
    split = validate_classification_spec(spec)
    if is_cv(spec):
        return split_cv_data(dataset, spec)
    if dataset.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    try:
        frame = dataset.handle
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or list(frame.columns) != [c.name for c in dataset.columns]
        ):
            raise ValueError("matching_nonempty_frame_required")
        if not set([*spec.features, spec.target]) <= set(frame.columns):
            raise ValueError("existing_features_and_target_required")
        labels = frame[spec.target]
        if labels.isna().any():
            raise ValueError("nonnull_labels_required")
        values = labels.to_list()
        label_type = type(values[0])
        if label_type not in {int, str} or any(type(value) is not label_type for value in values):
            raise ValueError("homogeneous_discrete_labels_required")
        counts = Counter(values)
        classes = tuple(sorted(counts))
        if len(classes) < 2 or any(count < 3 for count in counts.values()):
            raise ValueError("each_partition_requires_class_support")
        if spec.evaluation.metric in BINARY_METRICS and (
            len(classes) != 2
            or split.positive_label not in classes
            or type(split.positive_label) is not label_type
        ):
            raise ValueError("compatible_binary_labels_required")
        positions = np.arange(len(frame))
        train_validation, test = train_test_split(
            positions, test_size=split.test_fraction, random_state=split.seed, stratify=values
        )
        train, validation = train_test_split(
            train_validation,
            test_size=split.validation_fraction / (1 - split.test_fraction),
            random_state=split.seed,
            stratify=labels.iloc[train_validation].to_list(),
        )
        parts = []
        for indices in (train, validation, test):
            selected = frame.iloc[indices].copy(deep=True)
            if set(selected[spec.target]) != set(classes):
                raise ValueError("every_partition_requires_all_classes")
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
        return ClassificationData(*parts, classes, spec.target, split.positive_label, split_id)
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.split") from cause


def fit_classification_fold(data: ClassificationData, features: FeatureSpec, context: RunContext):
    if data.target in features.features:
        raise ConfigError("ml.features", "target_cannot_be_feature")
    fitted = fit_preprocessor(data.train, features, context)
    return fitted, fitted.transform(data.train), fitted.transform(data.validation)


def classification_score(actual, predicted, *, metric, classes, positive_label=None) -> float:
    import numpy as np
    from sklearn import metrics

    if metric in BINARY_METRICS and (
        len(classes) != 2 or positive_label is None or positive_label not in classes
    ):
        raise ConfigError("ml.split.positive_label", "explicit_binary_positive_label_required")
    try:
        actual = np.asarray(actual)
        predicted = np.asarray(predicted)
        if actual.ndim != 1 or not len(actual) or not set(actual.tolist()) <= set(classes):
            raise ValueError("known_actual_labels_required")
        if metric in {"roc_auc", "log_loss"}:
            if (
                predicted.shape != (len(actual), len(classes))
                or not np.isfinite(predicted).all()
                or (predicted < 0).any()
                or (predicted > 1).any()
                or not np.allclose(predicted.sum(axis=1), 1.0, rtol=1e-7, atol=1e-12)
            ):
                raise ValueError("normalized_finite_probabilities_required")
            if metric == "roc_auc":
                score = metrics.roc_auc_score(
                    actual == positive_label, predicted[:, classes.index(positive_label)]
                )
            else:
                if tuple(sorted(classes)) != tuple(classes):
                    raise ValueError("probabilities_follow_sorted_classes")
                score = metrics.log_loss(actual, predicted, labels=list(classes))
        else:
            if predicted.shape != actual.shape or not set(predicted.tolist()) <= set(classes):
                raise ValueError("known_predicted_labels_required")
            if metric == "accuracy":
                score = metrics.accuracy_score(actual, predicted)
            elif metric in {"f1", "precision", "recall"}:
                score = getattr(metrics, metric + "_score")(
                    actual, predicted, pos_label=positive_label, zero_division=0
                )
            else:
                raise ValueError("supported_classification_metric_required")
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("finite_metric_required")
        return score
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.evaluation.metric") from cause


def classification_features(spec: MLSpec) -> FeatureSpec:
    try:
        if "features" in spec.preprocessing:
            raise ValueError("features_are_declared_by_ml_intent")
        return FeatureSpec.model_validate({"features": spec.features, **spec.preprocessing})
    except (ValueError, TypeError) as cause:
        raise ConfigError("ml.preprocessing", "explicit_complete_feature_roles_required") from cause
