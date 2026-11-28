"""Planned Oracle Thin TCPS table reads with per-query exact numeric fetching."""

import math
import re
import ssl
from datetime import datetime, time
from decimal import Decimal
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, JsonValue

from gmldf.core.config import ConfigError, ConnectionSpec, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.sql import ReadBounds, fetch_bounded, native_frame, select_equal


class ConnectionOptions(Spec):
    host: str
    service_name: str
    port: Annotated[int, Field(ge=1, le=65535)] = 2484


class ReadOptions(ReadBounds):
    consistency: Literal["limited"]
    timeout_seconds: Annotated[float, Field(gt=0, le=(2**32 - 1) / 1000)] = 30.0
    filters: dict[str, JsonValue] = Field(default_factory=dict)


def validate_connection(connection):
    try:
        options = ConnectionOptions.model_validate(connection.options)
        if (
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", options.host) is None
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", options.service_name) is None
            or set(connection.credential_refs) != {"username", "password"}
        ):
            raise ValueError("explicit_host_service_and_sql_identity_required")
    except (TypeError, ValueError) as cause:
        raise ConfigError("connections.oracle", "tcps_sql_identity_options_required") from cause
    return options


def _error_code(cause):
    detail = cause.args[0] if cause.args else None
    code = getattr(detail, "code", None)
    if code in {1017, 28000, 28001}:
        return "AUTH_FAILED"
    if code in {904, 942, 1722, 1438}:
        return "DATA_INVALID"
    return "EXECUTION_FAILED"


def connect_oracle(options, secrets, *, timeout_seconds):
    import oracledb

    if not oracledb.is_thin_mode():
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="oracle.thin_mode")
    settings = validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )
    tls = ssl.create_default_context()
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    native = None
    try:
        native = oracledb.connect(
            host=settings.host,
            port=settings.port,
            service_name=settings.service_name,
            protocol="tcps",
            user=secrets["username"].reveal(),
            password=secrets["password"].reveal(),
            ssl_server_dn_match=True,
            ssl_context=tls,
            retry_count=0,
            tcp_connect_timeout=timeout_seconds,
        )
        native.call_timeout = max(1, math.ceil(timeout_seconds * 1000))
        native.autocommit = False
        return native
    except Exception as cause:
        if native is not None:
            native.close()
        raise FrameworkError(_error_code(cause), path="connections.oracle") from cause


def validate_source(source, connection):
    validate_connection(connection)
    if (
        source.connector != "oracle"
        or source.location is not None
        or source.query is not None
        or source.format is not None
    ):
        raise ConfigError(f"sources.{source.id}", "explicit_table_read_required")
    try:
        options = ReadOptions.model_validate(source.options)
    except (ValueError, TypeError) as cause:
        raise ConfigError(
            f"sources.{source.id}.options", "bounded_read_options_required"
        ) from cause
    if not source.columns or any(
        dtype not in {"string", "int64", "float64", "boolean", "decimal", "date", "timestamp"}
        for dtype in source.columns.values()
    ):
        raise ConfigError(f"sources.{source.id}.columns", "explicit_native_column_types_required")
    if not isinstance(source.table, str) or len(source.table.split(".")) > 2:
        raise ConfigError(f"sources.{source.id}.table", "table_or_schema_table_required")
    sql, values = select_equal(source.table, list(source.columns), options.filters, "oracle")
    return options, sql, values


def _metadata(description, columns):
    import oracledb as db

    if description is None or [item[0] for item in description] != list(columns):
        raise FrameworkError("DATA_INVALID", path="oracle.columns")
    supported = {
        "string": {db.DB_TYPE_VARCHAR, db.DB_TYPE_NVARCHAR, db.DB_TYPE_CHAR, db.DB_TYPE_NCHAR},
        "int64": {db.DB_TYPE_NUMBER},
        "decimal": {db.DB_TYPE_NUMBER},
        "float64": {db.DB_TYPE_BINARY_DOUBLE, db.DB_TYPE_BINARY_FLOAT},
        "boolean": {db.DB_TYPE_BOOLEAN},
        "date": {db.DB_TYPE_DATE},
        "timestamp": {db.DB_TYPE_DATE},
    }
    if any(
        item[1] not in supported[dtype]
        for item, dtype in zip(description, columns.values(), strict=True)
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="oracle.column_types")


def _convert(rows, columns):
    result = []
    for row in rows:
        converted = []
        for value, dtype in zip(row, columns.values(), strict=True):
            if value is not None:
                if dtype == "int64" and isinstance(value, Decimal):
                    if (
                        not value.is_finite()
                        or not -(2**63) <= value < 2**63
                        or value.to_integral_value() != value
                    ):
                        raise FrameworkError("DATA_INVALID", path="oracle.columns")
                    value = int(value)
                elif dtype == "decimal" and type(value) is int:
                    value = Decimal(value)
                elif dtype == "date" and isinstance(value, datetime):
                    if value.tzinfo is not None or value.time() != time(0, 0):
                        raise FrameworkError("DATA_INVALID", path="oracle.columns")
                    value = value.date()
            converted.append(value)
        result.append(tuple(converted))
    return result


def read_table(factory, connection, source, context):
    options, statement, parameters = validate_source(source, connection)
    database = connect_store(factory, connection, context, timeout_seconds=options.timeout_seconds)
    cursor = None
    try:
        try:
            cursor = database.cursor()
            cursor.arraysize = min(options.batch_rows, options.max_rows + 1)
            cursor.prefetchrows = 0
            check_context(context)
            cursor.execute("SET TRANSACTION READ ONLY")
            cursor.execute(statement, parameters, fetch_decimals=True, fetch_lobs=True)
            _metadata(cursor.description, source.columns)
            rows, snapshot = fetch_bounded(cursor, options, context=context)
            frame = native_frame(_convert(rows, source.columns), source.columns)
            check_context(context)
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                try:
                    database.rollback()
                finally:
                    database.close()
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError(_error_code(cause), path=f"sources.{source.id}") from cause
    settings = validate_connection(connection)
    uri = f"oracle://{settings.host}:{settings.port}/{quote(settings.service_name, safe='')}/{quote(source.table, safe='')}"
    return DatasetRef(
        id=source.id,
        engine="pandas",
        materialization="memory",
        row_count=len(frame),
        source_uri=uri,
        source_version=snapshot.model_dump_json(),
        columns=[
            ColumnSpec(name=name, dtype=dtype, nullable=True)
            for name, dtype in source.columns.items()
        ],
    ).with_handle(frame)


class OracleReader:
    from gmldf.core.capabilities import Capability
    from gmldf.core.runtime_profiles import PANDAS_LOCAL

    capabilities = (
        Capability(
            id="pandas_oracle_table_read",
            operation="read",
            engine="pandas",
            profile="local",
            connector="oracle",
            status="planned",
            install_extra="oracle",
            dependencies={
                **PANDAS_LOCAL,
                "oracledb": "26.2.0",
                "cryptography": "50.0.2",
                "cffi": "2.1.1",
                "pycparser": "3.12",
                "typing-extensions": "4.16.0",
            },
        ),
    )

    def __init__(self, connections):
        self._connections = connections

    def validate(self, source, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="pandas",
                profile="local",
                connector=source.connector,
                format=source.format,
            ),
            allowed=context.allowed_capabilities,
            path=f"sources.{source.id}.connector",
        )
        if source.connection not in self._connections:
            raise ConfigError(f"sources.{source.id}.connection", "named_connection_required")
        validate_source(source, self._connections[source.connection])

    def read(self, source, context):
        self.validate(source, context)
        return read_table(connect_oracle, self._connections[source.connection], source, context)
