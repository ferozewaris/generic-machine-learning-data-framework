"""Portable operation parameters and validation; no compute-backend imports."""

import math
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from gmldf.core.config import ConfigError, Spec, StepSpec, Text
from gmldf.processing.forecast_features import ForecastFeatureParams


class SelectParams(Spec):
    columns: Annotated[list[Text], Field(min_length=1)]


class CastParams(Spec):
    columns: Annotated[
        dict[str, Literal["string", "int64", "float64", "date", "timestamp"]], Field(min_length=1)
    ]
    date_formats: dict[str, Text] = Field(default_factory=dict)
    utc: bool = False


class RenameParams(Spec):
    columns: Annotated[dict[str, Text], Field(min_length=1)]


class FilterParams(Spec):
    column: Text
    operator: Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "is_null", "is_not_null"]
    value: JsonValue = None

    @model_validator(mode="after")
    def predicate_value(self):
        if self.operator in {"is_null", "is_not_null"}:
            if "value" in self.model_fields_set:
                raise ValueError("null_predicate_has_no_value")
        elif self.operator == "in":
            if (
                not isinstance(self.value, list)
                or not self.value
                or any(value is None or isinstance(value, (dict, list)) for value in self.value)
            ):
                raise ValueError("scalar_list_required")
        elif self.value is None or isinstance(self.value, (dict, list)):
            raise ValueError("scalar_required")
        return self


class FillParams(Spec):
    values: Annotated[dict[str, JsonValue], Field(min_length=1)]

    @model_validator(mode="after")
    def constants(self):
        if any(value is None or isinstance(value, (dict, list)) for value in self.values.values()):
            raise ValueError("nonnull_constants_required")
        return self


class JoinParams(Spec):
    keys: Annotated[list[Text], Field(min_length=1)]
    how: Literal["inner", "left", "right", "full"]
    suffixes: Annotated[list[Text], Field(min_length=2, max_length=2)] | None = None

    @model_validator(mode="after")
    def unique_keys(self):
        if len(self.keys) != len(set(self.keys)):
            raise ValueError("unique_join_keys_required")
        return self


class Aggregation(Spec):
    column: Text
    function: Literal["sum", "count", "mean", "min", "max"]


class AggregateParams(Spec):
    by: Annotated[list[Text], Field(min_length=1)]
    aggregations: Annotated[dict[Text, Aggregation], Field(min_length=1)]

    @model_validator(mode="after")
    def names(self):
        if len(self.by) != len(set(self.by)) or set(self.by) & set(self.aggregations):
            raise ValueError("unique_group_and_output_names_required")
        return self


class SortParams(Spec):
    by: Annotated[list[Text], Field(min_length=1)]
    ascending: bool | list[bool] = True
    nulls: Literal["first", "last"] = "last"


PARAMETERS = {
    "select": SelectParams,
    "cast": CastParams,
    "sort": SortParams,
    "rename": RenameParams,
    "filter": FilterParams,
    "fill": FillParams,
    "join": JoinParams,
    "aggregate": AggregateParams,
    "forecast_features": ForecastFeatureParams,
}


def prepare_step(step: StepSpec):
    expected = 2 if step.operation == "join" else 1
    if len(step.inputs) != expected or len(set(step.inputs)) != expected:
        raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_inputs_required")
    params_model = PARAMETERS[step.operation]
    try:
        params = params_model.model_validate(step.params)
        if isinstance(params, SelectParams) and len(params.columns) != len(set(params.columns)):
            raise ValueError("duplicate_columns")
        if isinstance(params, SortParams):
            if len(params.by) != len(set(params.by)):
                raise ValueError("duplicate_sort_columns")
            if isinstance(params.ascending, list) and len(params.ascending) != len(params.by):
                raise ValueError("sort_direction_count_mismatch")
        if isinstance(params, CastParams):
            dates = {
                name for name, dtype in params.columns.items() if dtype in {"date", "timestamp"}
            }
            if set(params.date_formats) != dates:
                raise ValueError("explicit_date_formats_required")
    except ValueError as cause:
        raise ConfigError(f"steps.{step.id}.params", "invalid_parameters") from cause
    return params


def validate_constant(dtype, value):
    valid = (
        dtype == "string"
        and type(value) is str
        or dtype == "int64"
        and type(value) is int
        and -(2**63) <= value <= 2**63 - 1
        or dtype == "float64"
        and type(value) in {int, float}
        and math.isfinite(value)
    )
    if not valid:
        raise ValueError("matching_scalar_type_required")
