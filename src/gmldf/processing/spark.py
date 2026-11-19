"""Native Spark operations; the caller owns the session and distributed frame."""

from collections.abc import Mapping, Sequence

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.params import (
    CastParams,
    FillParams,
    FilterParams,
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
        for name in ("select", "rename", "cast", "filter", "fill", "sort")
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
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="steps")
        if dataset.engine != "spark":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        prepared, current = [], dataset.id
        for step in steps:
            params = self._prepare_step(step, context)
            if step.inputs != [current]:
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
                if isinstance(params, SelectParams):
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
