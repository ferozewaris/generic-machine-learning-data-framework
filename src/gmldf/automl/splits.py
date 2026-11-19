"""Explicit group/time CV partitions; test rows never enter development folds."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from gmldf.core.config import ConfigError, MLSpec, Spec, validate_ml_intent
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, UTCTime

CV_METHODS = {"group_kfold", "temporal_cv"}


class GroupCVSpec(Spec):
    method: Literal["group_kfold"]
    n_splits: Annotated[int, Field(ge=2, le=20)]
    test_fraction: Annotated[float, Field(gt=0, lt=1)]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    positive_label: str | int | None = None


class TemporalCVSpec(Spec):
    method: Literal["temporal_cv"]
    n_splits: Annotated[int, Field(ge=2, le=20)]
    validation_steps: Annotated[int, Field(ge=1)]
    gap_steps: Annotated[int, Field(ge=0)]
    test_start: UTCTime
    test_end: UTCTime
    positive_label: str | int | None = None

    @field_validator("test_start", "test_end", mode="before")
    @classmethod
    def utc_cutoff(cls, value):
        if isinstance(value, str):
            if re.search(r"\.\d{7,}", value):
                raise ValueError("microsecond_cutoff_required")
            value = datetime.fromisoformat(value)
        if (
            not isinstance(value, datetime)
            or value.tzinfo is None
            or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("explicit_utc_cutoff_required")
        return value

    @model_validator(mode="after")
    def ordered_cutoffs(self):
        if self.test_start > self.test_end:
            raise ValueError("ordered_test_cutoffs_required")
        return self


CVSpec = GroupCVSpec | TemporalCVSpec


def is_cv(spec):
    return spec.split.get("method") in CV_METHODS


def validate_cv_spec(spec):
    validate_ml_intent(spec)
    if spec.task not in {"classification", "regression"}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.task")
    try:
        model = GroupCVSpec if spec.split.get("method") == "group_kfold" else TemporalCVSpec
        split = model.model_validate(spec.split)
    except ValueError as cause:
        raise ConfigError("ml.split", "explicit_group_or_temporal_cv_required") from cause
    if (
        not spec.target
        or not spec.features
        or spec.target in spec.features
        or len(set(spec.features)) != len(spec.features)
    ):
        raise ConfigError("ml.features", "unique_features_and_separate_target_required")
    if spec.frequency or spec.horizon:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.split")
    if isinstance(split, GroupCVSpec):
        if (
            not spec.group_columns
            or len(set(spec.group_columns)) != len(spec.group_columns)
            or spec.time_column
        ):
            raise ConfigError("ml.group_columns", "explicit_disjoint_group_protocol_required")
        auxiliary = spec.group_columns
    else:
        if not spec.time_column or spec.group_columns:
            raise ConfigError("ml.time_column", "explicit_temporal_protocol_required")
        auxiliary = [spec.time_column]
    if set(auxiliary) & {spec.target, *spec.features}:
        raise ConfigError("ml.features", "split_identity_cannot_be_learned_or_target")
    if spec.task == "regression" and split.positive_label is not None:
        raise ConfigError("ml.split.positive_label", "classification_only")
    if (
        spec.task == "classification"
        and spec.evaluation.metric in {"f1", "precision", "recall", "roc_auc"}
        and split.positive_label is None
    ):
        raise ConfigError("ml.split.positive_label", "explicit_binary_positive_label_required")
    return split


def _part(dataset, positions):
    frame = dataset.handle.iloc[positions].copy(deep=True)
    return dataset.model_copy(update={"row_count": len(frame)}).with_handle(frame)


@dataclass(frozen=True)
class CVFold:
    id: str
    split_id: str
    _source: DatasetRef = field(repr=False)
    _train: object = field(repr=False)
    _validation: object = field(repr=False)
    train_cutoff: datetime | None = None
    validation_start: datetime | None = None
    validation_end: datetime | None = None

    @property
    def train(self):
        return _part(self._source, self._train)

    @property
    def validation(self):
        return _part(self._source, self._validation)


@dataclass(frozen=True)
class CVData:
    development: DatasetRef
    test: DatasetRef
    folds: tuple[CVFold, ...]
    classes: tuple[str | int, ...]
    target: str
    positive_label: str | int | None
    split_id: str
    protocol: str
    time_column: str | None

    @property
    def train(self):
        return self.development

    @property
    def validation(self):
        frame = self.development.handle.iloc[:0].copy(deep=True)
        return self.development.model_copy(update={"row_count": 0}).with_handle(frame)


def _identity(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def split_cv_data(dataset, spec):
    try:
        spec = MLSpec.model_validate(spec.model_dump())
    except (ValueError, AttributeError) as cause:
        raise ConfigError("ml", "valid_ml_spec_required") from cause
    split = validate_cv_spec(spec)
    if dataset.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, TimeSeriesSplit

    try:
        frame = dataset.handle
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or frame.columns.to_list() != [c.name for c in dataset.columns]
            or dataset.row_count is not None
            and dataset.row_count != len(frame)
        ):
            raise ValueError("matching_nonempty_frame_required")
        if not {
            spec.target,
            *spec.features,
            *spec.group_columns,
            *([spec.time_column] if spec.time_column else []),
        } <= set(frame.columns):
            raise ValueError("existing_intent_columns_required")
        columns = {c.name: c for c in dataset.columns}
        classes = ()
        if spec.task == "classification":
            values = frame[spec.target].to_list()
            kind = type(values[0])
            if (
                frame[spec.target].isna().any()
                or kind not in {str, int}
                or any(type(v) is not kind for v in values)
            ):
                raise ValueError("homogeneous_discrete_labels_required")
            classes = tuple(sorted(set(values)))
            if len(classes) < 2:
                raise ValueError("multiple_classes_required")
            if spec.evaluation.metric in {"f1", "precision", "recall", "roc_auc"} and (
                len(classes) != 2
                or split.positive_label not in classes
                or type(split.positive_label) is not kind
            ):
                raise ValueError("compatible_binary_labels_required")
        else:
            from gmldf.automl.regression import numeric_target

            numeric_target(dataset, spec.target)
        if isinstance(split, GroupCVSpec):
            for name in spec.group_columns:
                expected = (
                    str
                    if columns[name].dtype == "string"
                    else int
                    if columns[name].dtype == "int64"
                    else None
                )
                if (
                    expected is None
                    or frame[name].isna().any()
                    or any(type(v) is not expected for v in frame[name].to_list())
                ):
                    raise ValueError("nonnull_discrete_groups_required")
            groups = pd.factorize(pd.MultiIndex.from_frame(frame[spec.group_columns]), sort=True)[0]
            positions = np.arange(len(frame))
            dev_indices, test_indices = next(
                GroupShuffleSplit(
                    n_splits=1, test_size=split.test_fraction, random_state=split.seed
                ).split(positions, groups=groups)
            )
            fold_indices = list(
                GroupKFold(n_splits=split.n_splits, shuffle=True, random_state=split.seed).split(
                    dev_indices, groups=groups[dev_indices]
                )
            )
            time_values = None
        else:
            series = frame[spec.time_column]
            if (
                columns[spec.time_column].dtype != "timestamp"
                or not pd.api.types.is_datetime64_any_dtype(series.dtype)
                or series.dt.tz is None
                or series.isna().any()
            ):
                raise ValueError("aware_nonnull_timestamps_required")
            times = pd.DatetimeIndex(series).tz_convert("UTC")
            if (times.nanosecond != 0).any() or (times > split.test_end).any():
                raise ValueError("microsecond_times_within_declared_end_required")
            grid = times.unique().sort_values()
            dev_times = grid[grid < split.test_start]
            if split.gap_steps:
                dev_times = dev_times[: -split.gap_steps]
            dev_indices = np.flatnonzero(times.isin(dev_times))
            test_indices = np.flatnonzero((times >= split.test_start) & (times <= split.test_end))
            time_values = times[dev_indices]
            fold_indices = []
            for train_times, val_times in TimeSeriesSplit(
                n_splits=split.n_splits, test_size=split.validation_steps, gap=split.gap_steps
            ).split(dev_times):
                fold_indices.append(
                    (
                        np.flatnonzero(time_values.isin(dev_times[train_times])),
                        np.flatnonzero(time_values.isin(dev_times[val_times])),
                    )
                )
        if not len(dev_indices) or not len(test_indices):
            raise ValueError("nonempty_development_and_test_required")
        development, test = _part(dataset, dev_indices), _part(dataset, test_indices)

        def check(indices):
            actual = development.handle[spec.target].iloc[indices]
            if not len(actual) or classes and set(actual) != set(classes):
                raise ValueError("complete_partition_class_support_required")
            if spec.task == "regression" and (
                (spec.evaluation.metric == "r2" and (len(actual) < 2 or actual.nunique() < 2))
                or (spec.evaluation.metric == "mape" and (actual == 0).any())
            ):
                raise ValueError("metric_compatible_partition_required")

        if classes and set(test.handle[spec.target]) != set(classes):
            raise ValueError("complete_test_class_support_required")
        folds = []
        for index, (train, validation) in enumerate(fold_indices):
            check(train)
            check(validation)
            bounds = (
                (None, None, None)
                if time_values is None
                else (
                    time_values[train].max().to_pydatetime(),
                    time_values[validation].min().to_pydatetime(),
                    time_values[validation].max().to_pydatetime(),
                )
            )
            identity = _identity(
                {
                    "train": dev_indices[train].tolist(),
                    "validation": dev_indices[validation].tolist(),
                }
            )
            folds.append(CVFold(f"fold_{index}", identity, development, train, validation, *bounds))
        identity = _identity(
            {
                "dataset": dataset.id,
                "source_version": dataset.source_version,
                "protocol": split.model_dump(mode="json"),
                "development": dev_indices.tolist(),
                "test": test_indices.tolist(),
                "folds": [f.split_id for f in folds],
            }
        )
        return CVData(
            development,
            test,
            tuple(folds),
            classes,
            spec.target,
            split.positive_label,
            identity,
            split.method,
            spec.time_column,
        )
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.split") from cause
