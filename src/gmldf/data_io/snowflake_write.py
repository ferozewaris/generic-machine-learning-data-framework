"""Bounded, single-statement Snowflake create-only publication; never stages data."""

from decimal import Decimal, localcontext
from typing import Annotated
from uuid import UUID

from pydantic import Field

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import WriteReceipt
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.snowflake import connect_external, validate_connection, validate_host
from gmldf.data_io.sql import DecimalType, prepare_rows, quote_identifier


class WriteOptions(Spec):
    max_rows: Annotated[int, Field(ge=1, le=10000)]
    max_bytes: Annotated[int, Field(ge=1, le=1024**2)]
    timeout_seconds: Annotated[int, Field(ge=1, le=86400)] = 30
    decimals: dict[str, DecimalType] = Field(default_factory=dict)


def validate_sink(sink):
    if sink.connector != "snowflake" or sink.mode != "error_if_exists":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"outputs.{sink.id}.mode")
    try:
        options = WriteOptions.model_validate(sink.options)
        if (
            not isinstance(sink.table, str)
            or len(sink.table.split(".")) != 3
            or sink.format is not None
            or sink.location is not None
        ):
            raise ValueError("explicit_new_table_required")
        quote_identifier(sink.table, "snowflake")
    except (TypeError, ValueError) as cause:
        raise ConfigError(f"outputs.{sink.id}", "bounded_new_snowflake_table_required") from cause
    return options


def create_statement(dataset, sink, options, context):
    rows, columns = prepare_rows(dataset, options, context)
    if len(rows) * len(columns) > 16384:
        raise FrameworkError("RESOURCE_LIMIT", path="snowflake.bindings")
    if set(options.decimals) != {name for name, dtype in columns.items() if dtype == "decimal"}:
        raise ConfigError("outputs.decimals", "explicit_precision_and_scale_required")
    types = {
        "int64": "BIGINT",
        "float64": "DOUBLE",
        "string": "VARCHAR",
        "boolean": "BOOLEAN",
        "date": "DATE",
        "timestamp": "TIMESTAMP_NTZ(6)",
    }
    definitions, expressions = [], []
    for index, (name, dtype) in enumerate(columns.items()):
        nullable = dataset.columns[index].nullable
        if not nullable and any(row[index] is None for row in rows):
            raise FrameworkError("DATA_INVALID", path="dataset.columns")
        if dtype == "decimal":
            spec = options.decimals[name]
            with localcontext() as numeric:
                numeric.prec = 80
                for row in rows:
                    value = row[index]
                    if value is not None and (
                        (value != 0 and abs(value) >= Decimal(10) ** (spec.precision - spec.scale))
                        or value.quantize(Decimal(1).scaleb(-spec.scale)) != value
                    ):
                        raise FrameworkError("DATA_INVALID", path="outputs.decimals")
            native_type = f"NUMBER({spec.precision},{spec.scale})"
        else:
            native_type = types[dtype]
        definitions.append(
            quote_identifier(name, "snowflake")
            + " "
            + native_type
            + ("" if nullable else " NOT NULL")
        )
        expressions.append(
            f"CAST({'column' + str(index + 1) if rows else 'NULL'} AS {native_type})"
        )
    statement = f"CREATE TABLE {quote_identifier(sink.table, 'snowflake')} ({', '.join(definitions)}) AS SELECT {', '.join(expressions)}"
    if rows:
        placeholders = "(" + ", ".join("?" for _ in columns) + ")"
        statement += " FROM VALUES " + ", ".join(placeholders for _ in rows)
    else:
        statement += " WHERE FALSE"
    if len(statement.encode("utf-8")) > 1024**2:
        raise FrameworkError("RESOURCE_LIMIT", path="snowflake.statement")
    return statement, tuple(value for row in rows for value in row), len(rows)


def write_table(factory, connection, dataset, sink, context):
    options = validate_sink(sink)
    settings = validate_connection(connection)
    validate_host(settings)
    statement, params, count = create_statement(dataset, sink, options, context)
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=f"snowflake://{settings.account}/" + "/".join(sink.table.split(".")),
        mode=sink.mode,
        commit_status="not_committed",
        source_version=dataset.source_version,
    )
    client = cursor = None
    try:
        try:
            client = connect_store(
                factory, connection, context, timeout_seconds=options.timeout_seconds
            )
            cursor = client.cursor()
            check_context(context)
            receipt = receipt.model_copy(update={"commit_status": "unknown"})
            cursor.execute(statement, params, timeout=options.timeout_seconds)
            # CTAS is one atomic DDL statement; a normal acknowledgement confirms its commit.
            receipt = receipt.model_copy(update={"commit_status": "committed"})
            query_id = str(UUID(cursor.sfqid))
            actual = cursor.stats.num_rows_inserted
            if actual is not None and (type(actual) is not int or actual != count):
                raise FrameworkError("DATA_INVALID", path="snowflake.commit_metrics")
            receipt = receipt.model_copy(update={"commit_id": query_id, "row_count": actual})
            check_context(context)
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                if client is not None:
                    client.close()
        return receipt
    except Exception as cause:
        failure = WriteFailure(receipt)
        FrameworkError.__init__(
            failure,
            public_error(cause).code,
            path=f"outputs.{sink.id}",
            retry_safety=receipt.retry_safety,
        )
        raise failure from cause


class SnowflakeWriter:
    from gmldf.core.capabilities import Capability
    from gmldf.data_io.snowflake import SnowflakeReader

    capabilities = (
        Capability(
            id="pandas_snowflake_table_create_external",
            operation="write",
            engine="pandas",
            profile="local",
            connector="snowflake",
            mode="error_if_exists",
            status="planned",
            install_extra="snowflake",
            dependencies=SnowflakeReader.capabilities[0].dependencies,
        ),
    )

    def __init__(self, connections):
        self._connections = connections

    def validate(self, sink, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="pandas",
                profile="local",
                connector=sink.connector,
                format=sink.format,
                mode=sink.mode,
            ),
            allowed=context.allowed_capabilities,
            path=f"outputs.{sink.id}.connector",
        )
        if sink.connection not in self._connections:
            raise ConfigError(f"outputs.{sink.id}.connection", "named_connection_required")
        validate_connection(self._connections[sink.connection])
        validate_sink(sink)

    def write(self, dataset, sink, context):
        self.validate(sink, context)
        return write_table(
            connect_external, self._connections[sink.connection], dataset, sink, context
        )
