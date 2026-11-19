"""Observation-based causal features; no sorting, lookahead, or learned imputation."""

import math
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, model_validator

from gmldf.core.config import Spec, Text
from gmldf.core.types import ColumnSpec

Window = Annotated[int, Field(ge=1, le=1_000_000)]


class ForecastFeatureParams(Spec):
    time_column: Text
    target: Text
    group_by: list[Text] = Field(default_factory=list)
    lags: list[Window] = Field(default_factory=list)
    rolling_windows: list[Window] = Field(default_factory=list)
    cutoff: Text
    missing_history: Literal["null", "drop", "error"]

    @model_validator(mode="after")
    def intent(self):
        cutoff = datetime.fromisoformat(self.cutoff.replace("Z", "+00:00"))
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("aware_cutoff_required")
        if self.time_column == self.target or {self.time_column, self.target} & set(self.group_by):
            raise ValueError("distinct_time_target_and_groups_required")
        for values in (self.lags, self.rolling_windows, self.group_by):
            if len(values) != len(set(values)):
                raise ValueError("unique_feature_settings_required")
        if not self.lags and not self.rolling_windows:
            raise ValueError("explicit_features_required")
        return self


def forecast_features(frame, params, types):
    import pandas as pd

    times, target = frame[params.time_column], frame[params.target]
    dtype = types[params.target].dtype
    if (
        types[params.time_column].dtype != "timestamp"
        or not pd.api.types.is_datetime64_any_dtype(times.dtype)
        or times.dt.tz is None
        or times.isna().any()
        or dtype not in {"int64", "float64"}
        or not (
            pd.api.types.is_integer_dtype(target.dtype) or pd.api.types.is_float_dtype(target.dtype)
        )
        or (dtype == "int64" and not pd.api.types.is_integer_dtype(target.dtype))
    ):
        raise ValueError("compatible_time_and_target_required")
    frame = frame.loc[times <= pd.Timestamp(params.cutoff)].reset_index(drop=True).copy()
    if (
        frame[params.group_by].isna().any().any()
        or frame[params.target].isna().any()
        or not frame[params.target].map(math.isfinite).all()
    ):
        raise ValueError("complete_finite_history_required")
    frame[params.target] = pd.array(
        frame[params.target], dtype="Int64" if dtype == "int64" else "Float64"
    )
    columns = dict(types)
    features = {}
    for window in params.lags:
        features[f"{params.target}__lag_{window}"] = ("lag", window, dtype)
    for window in params.rolling_windows:
        features[f"{params.target}__rolling_mean_{window}"] = ("rolling", window, "float64")
    if set(features) & set(frame.columns):
        raise ValueError("unique_feature_names_required")
    for name, (_, _, output_type) in features.items():
        frame[name] = pd.Series(
            pd.NA, index=frame.index, dtype="Int64" if output_type == "int64" else "Float64"
        )
        columns[name] = ColumnSpec(
            name=name, dtype=output_type, nullable=params.missing_history == "null"
        )
    groups = (
        frame.groupby(params.group_by, sort=False, observed=True).indices.values()
        if params.group_by
        else [frame.index]
    )
    for indices in groups:
        block = frame.loc[indices]
        if (
            not block[params.time_column].is_monotonic_increasing
            or block[params.time_column].duplicated().any()
        ):
            raise ValueError("ordered_unique_group_times_required")
        for name, (kind, window, _) in features.items():
            values = (
                block[params.target].shift(window)
                if kind == "lag"
                else block[params.target].shift(1).rolling(window, min_periods=window).mean()
            )
            frame.loc[indices, name] = values
    missing = frame[list(features)].isna().any(axis=1)
    if params.missing_history == "error" and missing.any():
        raise ValueError("history_required")
    if params.missing_history == "drop":
        frame = frame.loc[~missing].copy()
    return frame, columns
