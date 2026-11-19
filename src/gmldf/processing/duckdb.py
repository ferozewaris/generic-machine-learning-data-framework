"""Native DuckDB relation operations; configuration supplies names and typed values only."""

import hashlib
import json
import math
from collections.abc import Mapping
from uuid import uuid4

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import DUCKDB_LOCAL as DEPENDENCIES
from gmldf.core.types import DatasetRef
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


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def literal(value):
    if type(value) is str:
        return "'" + value.replace("'", "''") + "'"
    if type(value) is int or type(value) is float and math.isfinite(value):
        return str(value)
    raise ValueError("finite_typed_literal_required")


def relation_input(dataset):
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
    return frame, types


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
        for name in ("select", "rename", "cast", "filter", "fill", "sort", "aggregate", "join")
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
        if isinstance(dataset, Mapping):
            if len(steps) != 1:
                raise ConfigError("steps", "one_named_join_step_required")
            return self._join(dataset, steps[0], context)
        if dataset.engine != "duckdb":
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
        frame, types = relation_input(dataset)
        for step, params in prepared:
            try:
                if isinstance(params, AggregateParams):
                    frame, types = aggregate_relation(frame, params, types)
                elif isinstance(params, SelectParams):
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

    def _join(self, datasets, step, context):
        params = self._prepare_step(step, context)
        if not isinstance(params, JoinParams) or set(datasets) != set(step.inputs):
            raise ConfigError(f"steps.{step.id}.inputs", "explicit_named_join_inputs_required")
        try:
            sources = [datasets[name] for name in step.inputs]
            frames, types = [], []
            for name, source in zip(step.inputs, sources, strict=True):
                if not isinstance(source, DatasetRef) or source.id != name:
                    raise ValueError("matching_input_identity_required")
                if source.engine != "duckdb":
                    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
                frame, columns = relation_input(source)
                frames.append(frame.materialize())
                types.append(columns)
            for key in params.keys:
                dtype = types[0][key].dtype
                if dtype != types[1][key].dtype or dtype not in {"int64", "float64", "string"}:
                    raise ValueError("matching_supported_key_types_required")
                if dtype == "float64" and any(
                    frame.filter(
                        f"{identifier(key)} IS NOT NULL AND NOT isfinite({identifier(key)})"
                    ).shape[0]
                    for frame in frames
                ):
                    raise ValueError("finite_join_keys_required")
            overlap = (set(frames[0].columns) & set(frames[1].columns)) - set(params.keys)
            if overlap and params.suffixes is None:
                raise ValueError("explicit_suffixes_required")
            suffixes = params.suffixes or ["", ""]
            schema, projections = [], []
            aliases = ["gmldf_left", "gmldf_right"]
            for index, source in enumerate(sources):
                frames[index] = frames[index].set_alias(aliases[index])
                for column in source.columns:
                    if index == 1 and column.name in params.keys:
                        continue
                    name = column.name + suffixes[index] if column.name in overlap else column.name
                    expression = f"{identifier(aliases[index])}.{identifier(column.name)}"
                    if column.name in params.keys:
                        expression = f"coalesce({identifier(aliases[0])}.{identifier(column.name)},{identifier(aliases[1])}.{identifier(column.name)})"
                    projections.append(f"{expression} AS {identifier(name)}")
                    schema.append(column.model_copy(update={"name": name, "nullable": True}))
            if len({column.name for column in schema}) != len(schema):
                raise ValueError("unique_output_names_required")
            condition = " AND ".join(
                f"{identifier(aliases[0])}.{identifier(key)}={identifier(aliases[1])}.{identifier(key)}"
                for key in params.keys
            )
            frame = (
                frames[0]
                .join(frames[1], condition, how="outer" if params.how == "full" else params.how)
                .project(",".join(projections))
                .materialize()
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
                engine="duckdb",
                materialization="memory",
                columns=schema,
                row_count=frame.shape[0],
                source_version=version,
            ).with_handle(frame)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause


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


def aggregate_relation(frame, params, types):
    if any(types[name].dtype not in {"string", "int64", "float64"} for name in params.by):
        raise ValueError("supported_group_types_required")
    groups = [identifier(name) for name in params.by]
    columns, expressions = {name: types[name] for name in params.by}, list(groups)
    for name, aggregation in params.aggregations.items():
        dtype, function = types[aggregation.column].dtype, aggregation.function
        if dtype not in {"string", "int64", "float64"} or (
            dtype == "string" and function in {"sum", "mean"}
        ):
            raise ValueError("supported_aggregation_pair_required")
        dtype = "int64" if function == "count" else "float64" if function == "mean" else dtype
        native = {"string": "VARCHAR", "int64": "BIGINT", "float64": "DOUBLE"}[dtype]
        function = "avg" if function == "mean" else function
        expressions.append(
            f"CAST({function}({identifier(aggregation.column)}) AS {native}) AS {identifier(name)}"
        )
        columns[name] = types[aggregation.column].model_copy(
            update={"name": name, "dtype": dtype, "nullable": function != "count"}
        )
    result = frame.aggregate(",".join(expressions), ",".join(groups))
    result = result.project(
        ",".join(
            f"CASE WHEN {identifier(name)} IS NULL OR isfinite({identifier(name)}) THEN {identifier(name)} ELSE error('nonfinite_aggregate') END AS {identifier(name)}"
            if column.dtype == "float64"
            else identifier(name)
            for name, column in columns.items()
        )
    )
    return result, columns
