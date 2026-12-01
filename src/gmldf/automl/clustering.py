"""Explicit bounded clustering holdouts and internal/external assessment semantics."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from gmldf.core.config import ConfigError, MLSpec, Spec, Text, validate_ml_intent
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef
from gmldf.processing.preprocessing import FeatureSpec

INTERNAL_METRICS = {"silhouette", "calinski_harabasz", "davies_bouldin"}


class ClusterSplitSpec(Spec):
    method: Literal["holdout_internal", "holdout_external"]
    validation_fraction: Annotated[float, Field(gt=0, lt=1)]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    row_id_column: Text
    max_assessment_rows: Annotated[int, Field(ge=3)]


@dataclass(frozen=True)
class ClusteringData:
    train: DatasetRef
    assessment: DatasetRef
    row_id_column: str
    protocol: str
    split_id: str
    label_column: str | None


def validate_clustering_spec(spec: MLSpec) -> ClusterSplitSpec:
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except (ValueError, AttributeError) as cause:
        raise ConfigError("ml", "valid_ml_spec_required") from cause
    validate_ml_intent(spec)
    if spec.task != "clustering":
        raise ConfigError("ml.task", "clustering_required")
    if not spec.features or len(set(spec.features)) != len(spec.features):
        raise ConfigError("ml.features", "explicit_unique_features_required")
    if spec.group_columns or spec.time_column or spec.frequency or spec.horizon:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.split")
    for index, algorithm in enumerate(spec.algorithms):
        if algorithm.name != "sklearn.kmeans":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"ml.algorithms.{index}.name")
    try:
        split = ClusterSplitSpec.model_validate(spec.split)
    except ValidationError as cause:
        raise ConfigError("ml.split", "explicit_bounded_clustering_holdout_required") from cause
    if (
        split.row_id_column in spec.features
        or split.row_id_column == "cluster"
        or spec.target in spec.features
        or spec.target == split.row_id_column
    ):
        raise ConfigError("ml.features", "row_identity_and_labels_cannot_be_features")
    if split.method == "holdout_internal":
        if spec.evaluation.metric not in INTERNAL_METRICS or spec.target is not None:
            raise ConfigError("ml.split", "internal_metric_without_external_labels_required")
    elif spec.evaluation.metric != "adjusted_rand_score" or not spec.target:
        raise ConfigError("ml.split", "explicit_external_label_metric_required")
    return split


def clustering_features(spec: MLSpec) -> FeatureSpec:
    try:
        if "features" in spec.preprocessing:
            raise ValueError("features_are_declared_by_ml_intent")
        return FeatureSpec.model_validate({"features": spec.features, **spec.preprocessing})
    except (ValueError, TypeError) as cause:
        raise ConfigError("ml.preprocessing", "explicit_complete_feature_roles_required") from cause


def row_identity(dataset: DatasetRef, name: str):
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
        values = frame[name]
        dtype = columns[name].dtype
        if (
            values.isna().any()
            or not values.is_unique
            or dtype not in {"string", "int64"}
            or dtype == "string"
            and not values.map(lambda value: type(value) is str).all()
            or dtype == "int64"
            and (
                not pd.api.types.is_integer_dtype(values.dtype)
                or not values.map(lambda value: -(2**63) <= int(value) < 2**63).all()
            )
        ):
            raise ValueError("unique_nonnull_supported_row_identity_required")
        return columns[name].model_copy(update={"nullable": False})
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="dataset.row_id") from cause


def split_clustering_data(dataset: DatasetRef, spec: MLSpec) -> ClusteringData:
    split = validate_clustering_spec(spec)
    if dataset.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    row_identity(dataset, split.row_id_column)
    import numpy as np
    from sklearn.model_selection import train_test_split

    try:
        frame = dataset.handle
        if not set(spec.features) <= set(frame.columns):
            raise ValueError("existing_features_required")
        if split.method == "holdout_external":
            labels = frame[spec.target]
            values = labels.to_list()
            if (
                labels.isna().any()
                or type(values[0]) not in {str, int}
                or any(type(value) is not type(values[0]) for value in values)
            ):
                raise ValueError("homogeneous_nonnull_external_labels_required")
        train, assessment = train_test_split(
            np.arange(len(frame)), test_size=split.validation_fraction, random_state=split.seed
        )
        if min(len(train), len(assessment)) < 3:
            raise ValueError("sufficient_training_and_assessment_rows_required")
        if len(assessment) > split.max_assessment_rows:
            raise FrameworkError("RESOURCE_LIMIT", path="ml.split.max_assessment_rows")
        parts = [
            dataset.model_copy(update={"row_count": len(indices)}).with_handle(
                frame.iloc[indices].copy(deep=True)
            )
            for indices in (train, assessment)
        ]
        identity = {
            "dataset": dataset.id,
            "source_version": dataset.source_version,
            "split": split.model_dump(),
            "positions": [indices.tolist() for indices in (train, assessment)],
        }
        split_id = (
            "sha256:"
            + hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        return ClusteringData(*parts, split.row_id_column, split.method, split_id, spec.target)
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.split") from cause


def clustering_score(matrix, assignments, *, metric, external_labels=None) -> float:
    import numpy as np
    from scipy.sparse import issparse
    from sklearn import metrics

    try:
        sparse = issparse(matrix)
        matrix = matrix if sparse else np.asarray(matrix, dtype="float64")
        assignments = np.asarray(assignments)
        if (
            matrix.ndim != 2
            or not matrix.shape[1]
            or matrix.shape[0] < 3
            or assignments.shape != (matrix.shape[0],)
            or assignments.dtype.kind not in {"i", "u"}
            or (assignments < 0).any()
            or not np.isfinite(matrix.data if sparse else matrix).all()
        ):
            raise ValueError("matching_finite_features_and_integer_assignments_required")
        clusters = np.unique(assignments).size
        if not 2 <= clusters < matrix.shape[0]:
            raise ValueError("nondegenerate_cluster_count_required")
        if sparse and metric in {"calinski_harabasz", "davies_bouldin"}:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.evaluation.metric")
        if metric == "adjusted_rand_score":
            labels = np.asarray(external_labels)
            if labels.shape != assignments.shape:
                raise ValueError("explicit_external_labels_required")
            values = labels.tolist()
            if type(values[0]) not in {str, int} or any(
                type(value) is not type(values[0]) for value in values
            ):
                raise ValueError("homogeneous_discrete_external_labels_required")
            score = metrics.adjusted_rand_score(labels, assignments)
        else:
            if external_labels is not None:
                raise ValueError("internal_metric_has_no_external_labels")
            function = {
                "silhouette": metrics.silhouette_score,
                "calinski_harabasz": metrics.calinski_harabasz_score,
                "davies_bouldin": metrics.davies_bouldin_score,
            }[metric]
            score = function(matrix, assignments)
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("finite_assessment_required")
        return score
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.evaluation.metric") from cause
