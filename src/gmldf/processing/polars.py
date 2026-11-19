"""Native Polars row operations under the portable operation contract."""

import hashlib
import json
from collections.abc import Mapping, Sequence

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import POLARS_LOCAL as DEPENDENCIES
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.params import (
    AggregateParams,
    CastParams,
    FillParams,
    FilterParams,
    JoinParams,
    RenameParams,
    SelectParams,
    SortParams,
    prepare_step,
    validate_constant,
)

ROWS = ("select", "rename", "cast", "filter", "fill", "sort")


class PolarsEngine:
    capabilities = tuple(
        Capability(
            id=f"polars_{name}",
            operation=name,
            engine="polars",
            profile="local",
            status="verified",
            dependencies=DEPENDENCIES,
            install_extra="polars",
        )
        for name in (*ROWS, "aggregate", "join")
    )

    def _prepare_step(self, step, context):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(operation=step.operation, engine="polars", profile="local"),
            allowed=context.allowed_capabilities,
            path=f"steps.{step.id}.operation",
        )
        return prepare_step(step)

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
        if dataset.engine != "polars":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        prepared, current = [], dataset.id
        for step in steps:
            params = self._prepare_step(step, context)
            if step.operation == "join" or step.inputs != [current]:
                raise ConfigError(f"steps.{step.id}.inputs", "single_named_input_required")
            prepared.append((step, params))
            current = step.id
        if not prepared:
            return dataset
        import polars as pl

        frame = dataset.handle
        types = {column.name: column for column in dataset.columns}
        if not isinstance(frame, pl.DataFrame) or frame.columns != list(types):
            raise FrameworkError("DATA_INVALID", path="dataset.handle")
        for step, params in prepared:
            try:
                if isinstance(params, AggregateParams):
                    frame, types = aggregate_frame(frame, params, types)
                elif isinstance(params, SelectParams):
                    frame = frame.select(params.columns)
                elif isinstance(params, RenameParams):
                    frame = frame.rename(params.columns, strict=True)
                    types = {
                        params.columns.get(name, name): column.model_copy(
                            update={"name": params.columns.get(name, name)}
                        )
                        for name, column in types.items()
                    }
                elif isinstance(params, FilterParams):
                    column = pl.col(params.column)
                    if params.operator == "is_null":
                        predicate = column.is_null()
                    elif params.operator == "is_not_null":
                        predicate = column.is_not_null()
                    else:
                        values = params.value if params.operator == "in" else [params.value]
                        for value in values:
                            validate_constant(types[params.column].dtype, value)
                        predicate = (
                            column.is_in(values)
                            if params.operator == "in"
                            else getattr(column, params.operator)(pl.lit(params.value))
                        )
                    frame = frame.filter(predicate)
                elif isinstance(params, FillParams):
                    for name, value in params.values.items():
                        validate_constant(types[name].dtype, value)
                    frame = frame.with_columns(
                        pl.col(name).fill_null(pl.lit(value, dtype=frame.schema[name]))
                        for name, value in params.values.items()
                    )
                elif isinstance(params, SortParams):
                    descending = (
                        [not value for value in params.ascending]
                        if isinstance(params.ascending, list)
                        else not params.ascending
                    )
                    frame = frame.sort(
                        params.by,
                        descending=descending,
                        nulls_last=params.nulls == "last",
                        maintain_order=True,
                    )
                elif isinstance(params, CastParams):
                    frame = cast_frame(frame, params)
                    types.update(
                        {
                            name: types[name].model_copy(update={"dtype": dtype})
                            for name, dtype in params.columns.items()
                        }
                    )
            except Exception as cause:
                raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
        return DatasetRef(
            id=current,
            engine="polars",
            materialization="memory",
            columns=[types[name] for name in frame.columns],
            row_count=frame.height,
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)

    def _join(self, datasets, step, context):
        params = self._prepare_step(step, context)
        if not isinstance(params, JoinParams) or set(datasets) != set(step.inputs):
            raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_join_inputs_required")
        import polars as pl

        try:
            sources = [datasets[name] for name in step.inputs]
            for name, source in zip(step.inputs, sources, strict=True):
                if not isinstance(source, DatasetRef) or source.id != name:
                    raise ValueError("matching_dataset_identity_required")
                if source.engine != "polars":
                    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
                if not isinstance(source.handle, pl.DataFrame) or source.handle.columns != [
                    column.name for column in source.columns
                ]:
                    raise ValueError("matching_frame_schema_required")
            types = [{column.name: column for column in source.columns} for source in sources]
            frames = [source.handle for source in sources]
            for key in params.keys:
                dtype = types[0][key].dtype
                if dtype != types[1][key].dtype or dtype not in {"string", "int64", "float64"}:
                    raise ValueError("matching_supported_key_types_required")
                expected = {"string": pl.String, "int64": pl.Int64, "float64": pl.Float64}[dtype]
                if any(frame.schema[key] != expected for frame in frames):
                    raise ValueError("matching_physical_key_types_required")
                if dtype == "float64" and any(
                    not frame[key].drop_nulls().is_finite().all() for frame in frames
                ):
                    raise ValueError("finite_join_keys_required")
            overlap = (set(frames[0].columns) & set(frames[1].columns)) - set(params.keys)
            if overlap and params.suffixes is None:
                raise ValueError("explicit_suffixes_required")
            suffixes, schema = params.suffixes or ["", ""], []
            for index, source in enumerate(sources):
                rename = {name: name + suffixes[index] for name in overlap}
                frames[index] = frames[index].rename(rename)
                for column in source.columns:
                    if index == 1 and column.name in params.keys:
                        continue
                    schema.append(
                        column.model_copy(
                            update={"name": rename.get(column.name, column.name), "nullable": True}
                        )
                    )
            if len({column.name for column in schema}) != len(schema):
                raise ValueError("unique_output_columns_required")
            frame = (
                frames[0]
                .join(frames[1], on=params.keys, how=params.how, nulls_equal=False, coalesce=True)
                .select(column.name for column in schema)
            )
            versions = {name: datasets[name].source_version for name in step.inputs}
            version = (
                "sha256:"
                + hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
                if all(value is not None for value in versions.values())
                else None
            )
            return DatasetRef(
                id=step.id,
                engine="polars",
                materialization="memory",
                columns=schema,
                row_count=frame.height,
                source_version=version,
            ).with_handle(frame)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause


def cast_frame(frame, params):
    import polars as pl

    for name, dtype in params.columns.items():
        series = frame.get_column(name)
        if dtype in {"int64", "float64"}:
            if series.dtype == pl.Boolean:
                raise ValueError("boolean_numeric_coercion_unsupported")
            if dtype == "int64" and series.dtype in {pl.Float32, pl.Float64}:
                values = series.drop_nulls()
                valid = (
                    values.is_finite()
                    & (values == values.floor())
                    & (values >= -(2**63))
                    & (values < 2**63)
                )
                if not valid.all():
                    raise ValueError("lossless_integer_cast_required")
            converted = series.cast(pl.Int64 if dtype == "int64" else pl.Float64, strict=True)
            if not converted.drop_nulls().is_finite().all():
                raise ValueError("finite_numeric_cast_required")
        elif dtype == "string":
            converted = series.cast(pl.String, strict=True)
        else:
            if series.dtype == pl.String:
                converted = series.str.to_datetime(
                    format=params.date_formats[name],
                    time_zone="UTC" if params.utc else None,
                    strict=True,
                    exact=True,
                )
            else:
                converted = series.cast(
                    pl.Datetime(time_zone="UTC" if params.utc else None), strict=True
                )
            if dtype == "date":
                from datetime import time

                if any(
                    value.time().replace(tzinfo=None) != time()
                    for value in converted.drop_nulls().to_list()
                ):
                    raise ValueError("midnight_date_required")
                converted = converted.dt.date()
        if converted.null_count() != series.null_count():
            raise ValueError("no_hidden_nulls_required")
        frame = frame.with_columns(converted)
    return frame


def aggregate_frame(frame, params, types):
    import polars as pl

    if any(types[name].dtype not in {"string", "int64", "float64"} for name in params.by):
        raise ValueError("supported_group_types_required")
    expressions, columns = [], {name: types[name] for name in params.by}
    for name, aggregation in params.aggregations.items():
        dtype, function = types[aggregation.column].dtype, aggregation.function
        if dtype not in {"string", "int64", "float64"} or (
            dtype == "string" and function in {"sum", "mean"}
        ):
            raise ValueError("supported_aggregation_pair_required")
        column = pl.col(aggregation.column)
        if function == "sum":
            total = column.cast(pl.Int128).sum() if dtype == "int64" else column.sum()
            expression = pl.when(column.count() > 0).then(total).otherwise(None)
        else:
            expression = getattr(column, function)()
        dtype = "int64" if function == "count" else "float64" if function == "mean" else dtype
        expressions.append(
            expression.cast(
                {"string": pl.String, "int64": pl.Int64, "float64": pl.Float64}[dtype], strict=True
            ).alias(name)
        )
        columns[name] = types[aggregation.column].model_copy(
            update={"name": name, "dtype": dtype, "nullable": function != "count"}
        )
    result = frame.group_by(params.by).agg(expressions)
    for name, column in columns.items():
        if column.dtype == "float64" and not result[name].drop_nulls().is_finite().all():
            raise ValueError("finite_aggregate_required")
    return result, columns
