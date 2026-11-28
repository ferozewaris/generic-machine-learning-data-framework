"""Planned SQL Server table reads via host-installed Microsoft ODBC Driver 18."""

import math
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, JsonValue

from gmldf.core.config import ConfigError, ConnectionSpec, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.sql import ReadBounds, fetch_bounded, select_equal


class ConnectionOptions(Spec):
    server: str
    database: str
    port: Annotated[int, Field(ge=1, le=65535)] = 1433


class ReadOptions(ReadBounds):
    consistency: Literal["limited"]
    timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    filters: dict[str, JsonValue] = Field(default_factory=dict)


def validate_connection(connection):
    try:
        options = ConnectionOptions.model_validate(connection.options)
        if (
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", options.server) is None
            or not options.database
            or "\x00" in options.database
            or set(connection.credential_refs) != {"username", "password"}
        ):
            raise ValueError("explicit_server_database_and_sql_identity_required")
    except (TypeError, ValueError) as cause:
        raise ConfigError("connections.sqlserver", "tls_sql_identity_options_required") from cause
    return options


def _error_code(cause):
    state = cause.args[0] if cause.args else None
    if state == "28000":
        return "AUTH_FAILED"
    if state in {"42S02", "42S22", "22003", "22007", "22018"}:
        return "DATA_INVALID"
    return "EXECUTION_FAILED"


def connect_sqlserver(options, secrets, *, timeout_seconds, readonly=True):
    import pyodbc

    parsed = validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )

    def field(value):
        return "{" + value.replace("}", "}}") + "}"

    text = (
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={parsed.server},{parsed.port};DATABASE={field(parsed.database)};"
        f"UID={field(secrets['username'].reveal())};PWD={field(secrets['password'].reveal())};"
        "Encrypt=yes;TrustServerCertificate=no;"
    )
    native = None
    try:
        native = pyodbc.connect(
            text, timeout=max(1, math.ceil(timeout_seconds)), autocommit=False, readonly=readonly
        )
        native.timeout = max(1, math.ceil(timeout_seconds))
        return native
    except Exception as cause:
        if native is not None:
            native.close()
        raise FrameworkError(_error_code(cause), path="connections.sqlserver") from cause


def validate_source(source, connection):
    validate_connection(connection)
    if (
        source.connector != "sqlserver"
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
    statement, values = select_equal(
        source.table, list(source.columns), options.filters, "sqlserver"
    )
    return options, statement, values


def native_frame(rows, columns):
    import pandas as pd

    values = {}
    checks = {
        "string": lambda v: isinstance(v, str),
        "int64": lambda v: type(v) is int and -(2**63) <= v < 2**63,
        "float64": lambda v: type(v) is float and math.isfinite(v),
        "boolean": lambda v: type(v) is bool,
        "decimal": lambda v: isinstance(v, Decimal) and v.is_finite(),
        "date": lambda v: type(v) is date,
        "timestamp": lambda v: isinstance(v, datetime) and v.tzinfo is None,
    }
    pandas_types = {
        "string": pd.StringDtype(storage="python"),
        "int64": "Int64",
        "float64": "Float64",
        "boolean": "boolean",
        "decimal": "object",
        "date": "object",
        "timestamp": "datetime64[us]",
    }
    if any(dtype not in checks for dtype in columns.values()):
        raise FrameworkError("DATA_INVALID", path="sql.columns")
    if any(len(row) != len(columns) for row in rows):
        raise FrameworkError("DATA_INVALID", path="sql.columns")
    for index, (name, dtype) in enumerate(columns.items()):
        cells = [row[index] for row in rows]
        if any(value is not None and not checks[dtype](value) for value in cells):
            raise FrameworkError("DATA_INVALID", path="sql.columns")
        values[name] = pd.Series(cells, dtype=pandas_types[dtype])
    return pd.DataFrame(values)


def read_table(factory, connection, source, context):
    options, statement, parameters = validate_source(source, connection)
    database = connect_store(factory, connection, context, timeout_seconds=options.timeout_seconds)
    cursor = None
    try:
        try:
            cursor = database.cursor()
            check_context(context)
            cursor.execute(statement, parameters)
            if cursor.description is None or [item[0] for item in cursor.description] != list(
                source.columns
            ):
                raise FrameworkError("DATA_INVALID", path=f"sources.{source.id}.columns")
            rows, snapshot = fetch_bounded(cursor, options, context=context)
            check_context(context)
            frame = native_frame(rows, source.columns)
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
    uri = f"sqlserver://{settings.server}:{settings.port}/{quote(settings.database, safe='')}/{quote(source.table, safe='')}"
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


class SQLServerReader:
    from gmldf.core.capabilities import Capability
    from gmldf.core.runtime_profiles import PANDAS_LOCAL

    capabilities = (
        Capability(
            id="pandas_sqlserver_table_read",
            operation="read",
            engine="pandas",
            profile="local",
            connector="sqlserver",
            status="planned",
            install_extra="sqlserver",
            dependencies={**PANDAS_LOCAL, "pyodbc": "5.5.0"},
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
        return read_table(connect_sqlserver, self._connections[source.connection], source, context)


class SQLServerTransaction:
    """The operator supplies an approved unique-key ledger; never create one implicitly."""

    def __init__(self, database, cursor, ledger):
        from gmldf.data_io.sql import quote_identifier

        if not isinstance(ledger, str) or len(ledger.split(".")) != 2:
            raise ConfigError("sqlserver.ledger", "explicit_schema_and_table_required")
        self.database, self.cursor = database, cursor
        self.ledger = quote_identifier(ledger, "sqlserver")

    def begin(self):
        self.cursor.execute("SET XACT_ABORT ON; SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")

    def claim(self, key, fingerprint):
        self.cursor.execute(
            f"SELECT [fingerprint], [row_count] FROM {self.ledger} WITH (UPDLOCK, HOLDLOCK) WHERE [write_key] = ?",
            (key,),
        )
        row = self.cursor.fetchone()
        if row is not None:
            if row[0] != fingerprint or type(row[1]) is not int or row[1] < 0:
                raise ConfigError("sqlserver.ledger", "changed_or_incomplete_write_identity")
            return row[1]
        self.cursor.execute(
            f"INSERT INTO {self.ledger} ([write_key], [fingerprint], [row_count]) VALUES (?, ?, NULL)",
            (key, fingerprint),
        )
        return None

    def finish(self, key, row_count):
        self.cursor.execute(
            f"UPDATE {self.ledger} SET [row_count] = ? WHERE [write_key] = ?", (row_count, key)
        )

    def commit(self):
        self.database.commit()

    def rollback(self):
        self.database.rollback()
