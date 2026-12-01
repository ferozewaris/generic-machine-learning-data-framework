"""Native Spark operations; the caller owns the session and distributed frame."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import reduce
from operator import and_

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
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

DEPENDENCIES = {"pyspark": "4.3.0", "py4j": "0.10.9.9"}


class SparkEngine:
    capabilities = tuple(
        Capability(
            id=f"spark_{name}",
            operation=name,
            engine="spark",
            profile="local",
            status="verified",
            dependencies=DEPENDENCIES,
            install_extra="spark",
        )
        for name in ("select", "rename", "cast", "filter", "fill", "sort", "join", "aggregate")
    )

    def _prepare_step(self, step, context):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(operation=step.operation, engine="spark", profile="local"),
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
        if dataset.engine != "spark":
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
        from pyspark.sql import functions as F

        try:
            frame, types = frame_input(dataset)
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="dataset.handle") from cause
        for step, params in prepared:
            try:
                if isinstance(params, AggregateParams):
                    frame, types = aggregate_frame(frame, params, types)
                elif isinstance(params, SelectParams):
                    if not set(params.columns) <= set(types):
                        raise ValueError("existing_columns_required")
                    frame = frame.select(*[column(name) for name in params.columns])
                elif isinstance(params, RenameParams):
                    if not set(params.columns) <= set(types):
                        raise ValueError("existing_columns_required")
                    names = [params.columns.get(name, name) for name in frame.columns]
                    if len(names) != len(set(names)):
                        raise ValueError("unique_output_columns_required")
                    frame = frame.toDF(*names)
                    types = {
                        params.columns.get(n, n): c.model_copy(
                            update={"name": params.columns.get(n, n)}
                        )
                        for n, c in types.items()
                    }
                elif isinstance(params, FilterParams):
                    dtype = types[params.column].dtype
                    value = column(params.column)
                    if params.operator == "is_null":
                        predicate = value.isNull()
                    elif params.operator == "is_not_null":
                        predicate = value.isNotNull()
                    else:
                        values = params.value if params.operator == "in" else [params.value]
                        for item in values:
                            validate_constant(dtype, item)
                        if params.operator == "in":
                            predicate = value.isin(values)
                        else:
                            operation = {
                                "eq": "__eq__",
                                "ne": "__ne__",
                                "lt": "__lt__",
                                "le": "__le__",
                                "gt": "__gt__",
                                "ge": "__ge__",
                            }[params.operator]
                            predicate = getattr(value, operation)(F.lit(params.value))
                    frame = frame.filter(predicate)
                elif isinstance(params, FillParams):
                    for name, value in params.values.items():
                        validate_constant(types[name].dtype, value)
                    frame = frame.select(
                        *[
                            F.coalesce(
                                column(n), F.lit(params.values[n]).cast(frame.schema[n].dataType)
                            ).alias(n)
                            if n in params.values
                            else column(n)
                            for n in frame.columns
                        ]
                    )
                elif isinstance(params, SortParams):
                    directions = (
                        params.ascending
                        if isinstance(params.ascending, list)
                        else [params.ascending] * len(params.by)
                    )
                    if not set(params.by) <= set(types):
                        raise ValueError("existing_columns_required")
                    frame = frame.orderBy(
                        *[
                            getattr(
                                column(n), f"{'asc' if ascending else 'desc'}_nulls_{params.nulls}"
                            )()
                            for n, ascending in zip(params.by, directions, strict=True)
                        ]
                    )
                elif isinstance(params, CastParams):
                    frame = cast_frame(frame, params, types)
                    types.update(
                        {
                            n: types[n].model_copy(update={"dtype": d})
                            for n, d in params.columns.items()
                        }
                    )
            except Exception as cause:
                raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
        return DatasetRef(
            id=current,
            engine="spark",
            materialization="table",
            columns=[types[n] for n in frame.columns],
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)

    def _join(self, datasets, step, context):
        params = self._prepare_step(step, context)
        if not isinstance(params, JoinParams) or set(datasets) != set(step.inputs):
            raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_join_inputs_required")
        from pyspark.sql import functions as F

        try:
            frames, types = [], []
            sources = [datasets[name] for name in step.inputs]
            aliases = ["gmldf_left", "gmldf_right"]
            for name, source in zip(step.inputs, sources, strict=True):
                if not isinstance(source, DatasetRef) or source.id != name:
                    raise ValueError("matching_input_identity_required")
                if source.engine != "spark":
                    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
                frame, schema = frame_input(source)
                frames.append(frame)
                types.append(schema)
            for key in params.keys:
                dtype = types[0][key].dtype
                if dtype not in {"int64", "float64", "string"} or dtype != types[1][key].dtype:
                    raise ValueError("matching_supported_key_types_required")
                if dtype == "float64":
                    for frame in frames:
                        if frame.filter(nonfinite(column(key))).limit(1).count():
                            raise ValueError("finite_join_keys_required")
            overlap = (set(frames[0].columns) & set(frames[1].columns)) - set(params.keys)
            if overlap and params.suffixes is None:
                raise ValueError("explicit_suffixes_required")
            suffixes, schema, projections = params.suffixes or ["", ""], [], []
            for index, source in enumerate(sources):
                frames[index] = frames[index].alias(aliases[index])
                for field in source.columns:
                    if index == 1 and field.name in params.keys:
                        continue
                    name = field.name + suffixes[index] if field.name in overlap else field.name
                    value = qualified(aliases[index], field.name)
                    if field.name in params.keys:
                        value = F.coalesce(
                            qualified(aliases[0], field.name), qualified(aliases[1], field.name)
                        )
                    projections.append(value.alias(name))
                    schema.append(field.model_copy(update={"name": name, "nullable": True}))
            if len({field.name for field in schema}) != len(schema):
                raise ValueError("unique_output_names_required")
            condition = reduce(
                and_,
                (qualified(aliases[0], key) == qualified(aliases[1], key) for key in params.keys),
            )
            frame = frames[0].join(frames[1], condition, params.how).select(*projections)
            versions = {name: datasets[name].source_version for name in step.inputs}
            version = (
                "sha256:"
                + hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
                if all(value is not None for value in versions.values())
                else None
            )
            return DatasetRef(
                id=step.id,
                engine="spark",
                materialization="table",
                columns=schema,
                source_version=version,
            ).with_handle(frame)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause


def qualified(alias, name):
    from pyspark.sql import functions as F

    return F.col(alias + ".`" + name.replace("`", "``") + "`")


def nonfinite(value):
    from pyspark.sql import functions as F

    return F.isnan(value) | (F.abs(value) == F.lit(float("inf")))


def aggregate_frame(frame, params, types):
    from pyspark.sql import functions as F

    if any(types[name].dtype not in {"string", "int64", "float64"} for name in params.by):
        raise ValueError("supported_group_types_required")
    expressions, columns, invalid = [], {name: types[name] for name in params.by}, []
    for name, aggregation in params.aggregations.items():
        dtype, function = types[aggregation.column].dtype, aggregation.function
        if dtype not in {"string", "int64", "float64"} or (
            dtype == "string" and function in {"sum", "mean"}
        ):
            raise ValueError("supported_aggregation_pair_required")
        value = column(aggregation.column)
        if function == "sum" and dtype == "int64":
            total = F.try_sum(value.cast("decimal(38,0)"))
            expression = total.try_cast("bigint")
            invalid.append((F.count(value) > 0) & expression.isNull())
        else:
            expression = getattr(F, "avg" if function == "mean" else function)(value)
        dtype = "int64" if function == "count" else "float64" if function == "mean" else dtype
        expressions.append(expression.alias(name))
        columns[name] = types[aggregation.column].model_copy(
            update={"name": name, "dtype": dtype, "nullable": function != "count"}
        )
    groups = [column(name) for name in params.by]
    if (
        invalid
        and frame.groupBy(*groups)
        .agg(reduce(lambda a, b: a | b, invalid).alias("gmldf_invalid"))
        .filter(column("gmldf_invalid"))
        .limit(1)
        .count()
    ):
        raise ValueError("integer_sum_overflow")
    result = frame.groupBy(*groups).agg(*expressions)
    for name, field in columns.items():
        if field.dtype == "float64" and result.filter(nonfinite(column(name))).limit(1).count():
            raise ValueError("finite_aggregation_required")
    return result, columns


def column(name):
    from pyspark.sql import functions as F

    return F.col("`" + name.replace("`", "``") + "`")


def frame_input(dataset):
    from pyspark.sql import DataFrame
    from pyspark.sql import types as T

    frame = dataset.handle
    types = {c.name: c for c in dataset.columns}
    physical = {
        "int64": T.LongType,
        "float64": T.DoubleType,
        "string": T.StringType,
        "boolean": T.BooleanType,
        "date": T.DateType,
        "timestamp": T.TimestampType,
    }
    if not isinstance(frame, DataFrame) or frame.isStreaming or frame.columns != list(types):
        raise ValueError("native_batch_frame_required")
    for field in frame.schema:
        if types[field.name].dtype not in physical or not isinstance(
            field.dataType, physical[types[field.name].dtype]
        ):
            raise ValueError("matching_physical_schema_required")
    return frame, types


def spark_format(value):
    # Translate only verified strftime tokens; unknown dialects must not be guessed.
    tokens = {"%Y": "yyyy", "%m": "MM", "%d": "dd", "%H": "HH", "%M": "mm", "%S": "ss", "%z": "XX"}
    parts, index = [], 0
    while index < len(value):
        if value[index] == "%":
            parts.append(tokens[value[index : index + 2]])
            index += 2
        else:
            parts.append("'" + value[index].replace("'", "''") + "'")
            index += 1
    return "".join(parts)


def cast_frame(frame, params, types):
    from pyspark.sql import functions as F

    for name, dtype in params.columns.items():
        source = column(name)
        source_type = types[name].dtype
        if dtype in {"int64", "float64"}:
            if source_type not in {"int64", "float64", "string"}:
                raise ValueError("supported_numeric_source_required")
            converted = source.try_cast("bigint" if dtype == "int64" else "double")
            invalid = source.isNotNull() & converted.isNull()
            if dtype == "int64":
                if source_type == "float64":
                    invalid = (
                        invalid
                        | (source != F.floor(source))
                        | (source >= F.lit(float(2**63)))
                        | (source < F.lit(float(-(2**63))))
                    )
                elif source_type == "string":
                    invalid = invalid | ~source.rlike(r"^[+-]?[0-9]+$")
            else:
                invalid = invalid | F.isnan(converted) | (F.abs(converted) == F.lit(float("inf")))
        elif dtype == "string":
            converted = source.cast("string")
            invalid = F.lit(False)
        else:
            if frame.sparkSession.conf.get("spark.sql.session.timeZone") != "UTC":
                raise ValueError("utc_session_required_for_temporal_cast")
            fmt = params.date_formats[name]
            if "%z" in fmt and not params.utc:
                raise ValueError("explicit_utc_conversion_required")
            if source_type == "string":
                converted = F.try_to_timestamp(source, F.lit(spark_format(fmt)))
            elif source_type in {"date", "timestamp"}:
                converted = source.cast("timestamp")
            else:
                raise ValueError("supported_temporal_source_required")
            invalid = source.isNotNull() & converted.isNull()
            if dtype == "date":
                invalid = invalid | (converted != F.date_trunc("day", converted))
                converted = converted.cast("date")
        if frame.filter(invalid).limit(1).count():
            raise ValueError("lossless_valid_cast_required")
        frame = frame.withColumn(name, converted)
    return frame


class Spark42Engine(SparkEngine):
    """Same native operations for the separately tested local Delta Spark4.2 profile."""

    capabilities = tuple(
        capability.model_copy(
            update={
                "id": "spark42_" + capability.operation,
                "dependencies": {"pyspark": "4.2.0", "py4j": "0.10.9.9"},
                "install_extra": "delta",
            }
        )
        for capability in SparkEngine.capabilities
    )
