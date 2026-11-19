"""Native DuckDB relation operations; configuration supplies names and typed values only."""

import math
from uuid import uuid4

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import DUCKDB_LOCAL as DEPENDENCIES
from gmldf.core.types import DatasetRef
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


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def literal(value):
    if type(value) is str:
        return "'" + value.replace("'", "''") + "'"
    if type(value) is int or type(value) is float and math.isfinite(value):
        return str(value)
    raise ValueError("finite_typed_literal_required")


class DuckDBEngine:
    capabilities = tuple(
        Capability(
            id=f"duckdb_{name}",
            operation=name,
            engine="duckdb",
            profile="local",
            status="verified",
            dependencies=DEPENDENCIES,
            install_extra="duckdb",
        )
        for name in ("select", "rename", "cast", "filter", "fill", "sort")
    )

    def _prepare_step(self, step, context):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(operation=step.operation, engine="duckdb", profile="local"),
            allowed=context.allowed_capabilities,
            path=f"steps.{step.id}.operation",
        )
        return prepare_step(step)

    def validate_step(self, step, context):
        self._prepare_step(step, context)

    def transform(self, dataset, steps, context):
        if dataset.engine != "duckdb":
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
        import duckdb

        frame = dataset.handle
        types = {column.name: column for column in dataset.columns}
        if not isinstance(frame, duckdb.DuckDBPyRelation) or frame.columns != list(types):
            raise FrameworkError("DATA_INVALID", path="dataset.handle")
        physical = {
            "string": {"VARCHAR"},
            "int64": {"BIGINT"},
            "float64": {"DOUBLE"},
            "boolean": {"BOOLEAN"},
            "date": {"DATE"},
            "timestamp": {"TIMESTAMP", "TIMESTAMP WITH TIME ZONE"},
        }
        if any(
            column.dtype in physical and str(native) not in physical[column.dtype]
            for column, native in zip(dataset.columns, frame.types, strict=True)
        ):
            raise FrameworkError("DATA_INVALID", path="dataset.columns")
        for step, params in prepared:
            try:
                if isinstance(params, SelectParams):
                    frame = frame.project(",".join(identifier(name) for name in params.columns))
                elif isinstance(params, RenameParams):
                    if set(params.columns) - set(frame.columns):
                        raise ValueError("existing_columns_required")
                    names = [params.columns.get(name, name) for name in frame.columns]
                    if len(names) != len(set(names)):
                        raise ValueError("unique_output_columns_required")
                    frame = frame.project(
                        ",".join(
                            f"{identifier(old)} AS {identifier(new)}"
                            for old, new in zip(frame.columns, names, strict=True)
                        )
                    )
                    types = {
                        params.columns.get(name, name): column.model_copy(
                            update={"name": params.columns.get(name, name)}
                        )
                        for name, column in types.items()
                    }
                elif isinstance(params, FilterParams):
                    column = identifier(params.column)
                    if params.operator in {"is_null", "is_not_null"}:
                        predicate = (
                            f"{column} IS {'NOT ' if params.operator == 'is_not_null' else ''}NULL"
                        )
                    else:
                        values = params.value if params.operator == "in" else [params.value]
                        for value in values:
                            validate_constant(types[params.column].dtype, value)
                        if params.operator == "in":
                            predicate = (
                                f"{column} IN ({','.join(literal(value) for value in values)})"
                            )
                        else:
                            operation = {
                                "eq": "=",
                                "ne": "<>",
                                "lt": "<",
                                "le": "<=",
                                "gt": ">",
                                "ge": ">=",
                            }[params.operator]
                            predicate = f"{column} {operation} {literal(params.value)}"
                    frame = frame.filter(predicate)
                elif isinstance(params, FillParams):
                    for name, value in params.values.items():
                        validate_constant(types[name].dtype, value)
                    frame = frame.project(
                        ",".join(
                            f"coalesce({identifier(name)},{literal(params.values[name])}) AS {identifier(name)}"
                            if name in params.values
                            else identifier(name)
                            for name in frame.columns
                        )
                    )
                elif isinstance(params, SortParams):
                    ordinal = "gmldf_order_" + uuid4().hex
                    frame = frame.project(f"*,row_number() OVER () AS {identifier(ordinal)}")
                    directions = (
                        params.ascending
                        if isinstance(params.ascending, list)
                        else [params.ascending] * len(params.by)
                    )
                    order = [
                        f"{identifier(name)} {'ASC' if ascending else 'DESC'} NULLS {params.nulls.upper()}"
                        for name, ascending in zip(params.by, directions, strict=True)
                    ]
                    frame = frame.order(",".join([*order, identifier(ordinal)]))
                    frame = frame.project(
                        ",".join(identifier(name) for name in frame.columns if name != ordinal)
                    )
                elif isinstance(params, CastParams):
                    frame = cast_relation(frame, params, types)
                    types.update(
                        {
                            name: types[name].model_copy(update={"dtype": dtype})
                            for name, dtype in params.columns.items()
                        }
                    )
                frame = frame.materialize()
            except Exception as cause:
                raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
        return DatasetRef(
            id=current,
            engine="duckdb",
            materialization="memory",
            columns=[types[name] for name in frame.columns],
            row_count=frame.shape[0],
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)


def cast_relation(frame, params, types):
    expressions = []
    for name in frame.columns:
        column = identifier(name)
        if name not in params.columns:
            expressions.append(column)
            continue
        dtype, source = params.columns[name], types[name].dtype
        if dtype in {"int64", "float64"}:
            if source == "boolean" or source not in {"string", "int64", "float64"}:
                raise ValueError("supported_numeric_cast_required")
            native = "BIGINT" if dtype == "int64" else "DOUBLE"
            expression = f"CAST({column} AS {native})"
            if dtype == "int64" and source == "string":
                expression = f"CASE WHEN {column} IS NULL OR regexp_full_match({column},'[+-]?[0-9]+') THEN {expression} ELSE error('invalid_integer_cast') END"
            elif dtype == "int64" and source == "float64":
                valid = f"isfinite({column}) AND trunc({column})={column} AND {column}>=-9223372036854775808 AND {column}<9223372036854775808"
                expression = f"CASE WHEN {column} IS NULL OR ({valid}) THEN {expression} ELSE error('lossy_integer_cast') END"
            elif dtype == "float64":
                expression = f"CASE WHEN {column} IS NULL OR isfinite({expression}) THEN {expression} ELSE error('nonfinite_cast') END"
        elif dtype == "string":
            expression = f"CAST({column} AS VARCHAR)"
        else:
            expression = (
                f"strptime({column},{literal(params.date_formats[name])})"
                if source == "string"
                else column
            )
            physical = str(frame.project(expression).types[0])
            if physical not in {"DATE", "TIMESTAMP", "TIMESTAMP WITH TIME ZONE"}:
                raise ValueError("supported_temporal_precision_required")
            if params.utc and physical != "TIMESTAMP WITH TIME ZONE":
                expression = f"timezone('UTC',CAST({expression} AS TIMESTAMP))"
                physical = "TIMESTAMP WITH TIME ZONE"
            if dtype == "date":
                if physical == "TIMESTAMP WITH TIME ZONE":
                    if not params.utc:
                        raise ValueError("explicit_utc_for_aware_date_required")
                    expression = f"timezone('UTC',{expression})"
                expression = f"CASE WHEN {column} IS NULL OR date_trunc('day',{expression})={expression} THEN CAST({expression} AS DATE) ELSE error('midnight_required') END"
        expressions.append(f"{expression} AS {column}")
    return frame.project(",".join(expressions))
