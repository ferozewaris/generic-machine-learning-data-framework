"""Stateless named pandas select/cast/sort operations."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, Spec, StepSpec, Text
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.forecast_features import ForecastFeatureParams, forecast_features

DEPENDENCIES = {"pandas": "3.1.1", "numpy": "2.4.6", "python-dateutil": "4.0.0", "tzdata": "2026.6"}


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


def _select(frame, params):
    return frame.loc[:, params.columns].copy()


def _cast(frame, params):
    import pandas as pd

    result = frame.copy()
    for name, dtype in params.columns.items():
        series = result[name]
        if dtype == "string":
            result[name] = series.astype("string")
        elif dtype in {"int64", "float64"}:
            if dtype == "int64" and pd.api.types.is_float_dtype(series.dtype):
                if (
                    not series.dropna()
                    .map(
                        lambda value: (
                            math.isfinite(value)
                            and float(value).is_integer()
                            and -(2**63) <= float(value) <= 2**63 - 1
                        )
                    )
                    .all()
                ):
                    raise ValueError("lossy_integer_cast")
            numeric = series.astype("Int64" if dtype == "int64" else "Float64")
            if (numeric.isna() & series.notna()).any() or not numeric.dropna().map(
                math.isfinite
            ).all():
                raise ValueError("nonfinite_numeric_cast")
            result[name] = numeric
        else:
            converted = pd.to_datetime(
                series, format=params.date_formats[name], errors="raise", exact=True, utc=params.utc
            )
            if (converted.isna() & series.notna()).any():
                raise ValueError("undeclared_null")
            if (
                dtype == "date"
                and not converted.dropna().eq(converted.dropna().dt.normalize()).all()
            ):
                raise ValueError("non_midnight_date")
            result[name] = converted
    return result


def _sort(frame, params):
    return frame.sort_values(
        by=params.by, ascending=params.ascending, na_position=params.nulls, kind="stable"
    )


def _rename(frame, params):
    result = frame.rename(columns=params.columns, errors="raise")
    if not result.columns.is_unique:
        raise ValueError("duplicate_columns")
    return result


def _check_constant(dtype, value):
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


def _filter(frame, params):
    series = frame[params.column]
    if params.operator == "is_null":
        mask = series.isna()
    elif params.operator == "is_not_null":
        mask = series.notna()
    elif params.operator == "in":
        mask = series.notna() & series.isin(params.value)
    else:
        mask = series.notna() & getattr(series, params.operator)(params.value).fillna(False)
    return frame.loc[mask].copy()


def _fill(frame, params):
    return frame.fillna(params.values)


def _aggregate(frame, params, types):
    import pandas as pd

    if any(types[name].dtype not in {"string", "int64", "float64"} for name in params.by):
        raise ValueError("unsupported_group_type")
    grouped = frame.groupby(params.by, dropna=False, sort=False, observed=True)
    values, columns = {}, {name: types[name] for name in params.by}
    for name, aggregation in params.aggregations.items():
        dtype = types[aggregation.column].dtype
        function = aggregation.function
        if dtype not in {"string", "int64", "float64"} or (
            function in {"sum", "mean"} and dtype == "string"
        ):
            raise ValueError("unsupported_aggregation_type")
        group = grouped[aggregation.column]
        if function == "sum" and dtype == "int64":
            native = group.agg(
                lambda series: (
                    sum(int(value) for value in series.dropna()) if series.notna().any() else pd.NA
                )
            )
        elif function == "sum":
            native = group.sum(min_count=1)
        else:
            native = getattr(group, function)()
        dtype = "int64" if function == "count" else "float64" if function == "mean" else dtype
        array = pd.array(
            native.tolist(),
            dtype={"string": "string", "int64": "Int64", "float64": "Float64"}[dtype],
        )
        if dtype == "float64" and not all(
            math.isfinite(value) for value in array if not pd.isna(value)
        ):
            raise ValueError("nonfinite_aggregation")
        values[name] = pd.Series(array, index=native.index)
        columns[name] = types[aggregation.column].model_copy(
            update={"name": name, "dtype": dtype, "nullable": function != "count"}
        )
    return pd.DataFrame(values).reset_index(), columns


OPERATIONS = {
    "select": (SelectParams, _select),
    "cast": (CastParams, _cast),
    "sort": (SortParams, _sort),
    "rename": (RenameParams, _rename),
    "filter": (FilterParams, _filter),
    "fill": (FillParams, _fill),
    "aggregate": (AggregateParams, _aggregate),
    "join": (JoinParams, None),
    "forecast_features": (ForecastFeatureParams, forecast_features),
}


class PandasEngine:
    capabilities = tuple(
        Capability(
            id=f"pandas_{name}",
            operation=name,
            engine="pandas",
            profile="local",
            status="verified",
            dependencies=DEPENDENCIES,
            install_extra="pandas",
        )
        for name in OPERATIONS
    )

    def _prepare_step(self, step: StepSpec, context: RunContext):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(operation=step.operation, engine="pandas", profile="local"),
            allowed=context.allowed_capabilities,
            path=f"steps.{step.id}.operation",
        )
        expected = 2 if step.operation == "join" else 1
        if len(step.inputs) != expected or len(set(step.inputs)) != expected:
            raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_inputs_required")
        params_model, operation = OPERATIONS[step.operation]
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
        return params, operation

    def validate_step(self, step: StepSpec, context: RunContext) -> None:
        self._prepare_step(step, context)

    def transform(
        self,
        dataset: DatasetRef | Mapping[str, DatasetRef],
        steps: Sequence[StepSpec],
        context: RunContext,
    ) -> DatasetRef:
        if isinstance(dataset, Mapping):
            if len(steps) != 1:
                raise ConfigError("steps", "one_named_join_step_required")
            return self._join(dataset, steps[0], context)
        if dataset.engine != "pandas":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        prepared = []
        current_id = dataset.id
        for step in steps:
            params, operation = self._prepare_step(step, context)
            if step.operation == "join" or step.inputs != [current_id]:
                raise ConfigError(f"steps.{step.id}.inputs", "single_named_input_required")
            prepared.append((step, params, operation))
            current_id = step.id
        if not prepared:
            return dataset
        import pandas as pd

        if not isinstance(dataset.handle, pd.DataFrame):
            raise FrameworkError("DATA_INVALID", path="dataset.handle")
        frame = dataset.handle
        types = {column.name: column for column in dataset.columns}
        if list(frame.columns) != list(types):
            raise FrameworkError("DATA_INVALID", path="dataset.columns")
        for step, params, operation in prepared:
            try:
                if isinstance(params, FilterParams) and params.operator not in {
                    "is_null",
                    "is_not_null",
                }:
                    values = params.value if params.operator == "in" else [params.value]
                    for value in values:
                        _check_constant(types[params.column].dtype, value)
                if isinstance(params, FillParams):
                    for name, value in params.values.items():
                        _check_constant(types[name].dtype, value)
                if isinstance(params, (AggregateParams, ForecastFeatureParams)):
                    frame, types = operation(frame, params, types)
                else:
                    frame = operation(frame, params)
            except Exception as cause:
                raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
            if step.operation == "rename":
                types = {
                    params.columns.get(name, name): column.model_copy(
                        update={"name": params.columns.get(name, name)}
                    )
                    for name, column in types.items()
                }
            if step.operation == "cast":
                types.update(
                    {
                        name: types[name].model_copy(update={"dtype": dtype})
                        for name, dtype in params.columns.items()
                    }
                )
        return DatasetRef(
            id=current_id,
            engine="pandas",
            materialization="memory",
            columns=[types[name] for name in frame.columns],
            row_count=len(frame),
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)

    def _join(self, datasets, step, context):
        params, _ = self._prepare_step(step, context)
        if not isinstance(params, JoinParams) or set(datasets) != set(step.inputs):
            raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_join_inputs_required")
        import pandas as pd

        try:
            sources = [datasets[name] for name in step.inputs]
            for name, source in zip(step.inputs, sources, strict=True):
                if not isinstance(source, DatasetRef) or source.id != name:
                    raise ValueError("matching_dataset_identity_required")
                if source.engine != "pandas":
                    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
                if not isinstance(source.handle, pd.DataFrame) or list(source.handle.columns) != [
                    column.name for column in source.columns
                ]:
                    raise ValueError("matching_frame_schema_required")
            frames = []
            for source in sources:
                integers = {
                    column.name: "int64" for column in source.columns if column.dtype == "int64"
                }
                frames.append(
                    _cast(source.handle, CastParams(columns=integers))
                    if integers
                    else source.handle
                )
            left, right = frames
            types = [{column.name: column for column in source.columns} for source in sources]
            for key in params.keys:
                if types[0][key].dtype != types[1][key].dtype or types[0][key].dtype not in {
                    "int64",
                    "float64",
                    "string",
                }:
                    raise ValueError("matching_supported_join_key_types_required")
            overlap = (set(left.columns) & set(right.columns)) - set(params.keys)
            if overlap and params.suffixes is None:
                raise ValueError("explicit_suffixes_required")
            suffixes = params.suffixes or ["", ""]
            schema = []
            for index, source in enumerate(sources):
                for column in source.columns:
                    if index == 1 and column.name in params.keys:
                        continue
                    name = column.name + suffixes[index] if column.name in overlap else column.name
                    schema.append(column.model_copy(update={"name": name, "nullable": True}))
            if len({column.name for column in schema}) != len(schema):
                raise ValueError("unique_join_output_names_required")
            left_valid, right_valid = (
                frame[params.keys].notna().all(axis=1) for frame in (left, right)
            )
            how = "outer" if params.how == "full" else params.how
            chunks = [
                left.loc[left_valid].merge(
                    right.loc[right_valid], on=params.keys, how=how, suffixes=suffixes
                )
            ]
            if params.how in {"left", "full"} and (~left_valid).any():
                chunks.append(
                    left.loc[~left_valid].merge(
                        right.iloc[:0], on=params.keys, how="left", suffixes=suffixes
                    )
                )
            if params.how in {"right", "full"} and (~right_valid).any():
                chunks.append(
                    left.iloc[:0].merge(
                        right.loc[~right_valid], on=params.keys, how="right", suffixes=suffixes
                    )
                )
            frame = pd.concat(chunks, ignore_index=True).loc[:, [column.name for column in schema]]
            versions = {name: datasets[name].source_version for name in step.inputs}
            source_version = (
                "sha256:"
                + hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
                if all(version is not None for version in versions.values())
                else None
            )
            return DatasetRef(
                id=step.id,
                engine="pandas",
                materialization="memory",
                columns=schema,
                row_count=len(frame),
                source_version=source_version,
            ).with_handle(frame)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
