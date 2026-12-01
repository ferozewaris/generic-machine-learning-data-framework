"""Explicit external/service OAuth Snowflake reads with bounded typed materialization."""

import json
import os
import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, JsonValue

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.sql import (
    ReadBounds,
    fetch_bounded,
    native_frame,
    quote_identifier,
    select_equal,
)


class ExternalConnection(Spec):
    mode: Literal["external"]
    account: str
    warehouse: str
    role: str


class NativeConnection(ExternalConnection):
    mode: Literal["native"]
    server_hostname: str


def validate_connection(connection):
    try:
        model = (
            NativeConnection if connection.options.get("mode") == "native" else ExternalConnection
        )
        options = model.model_validate(connection.options)
        pattern = (
            r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,252}"
            if options.mode == "native"
            else r"[a-z0-9][a-z0-9_]*-[a-z0-9][a-z0-9_]*"
        )
        if re.fullmatch(pattern, options.account) is None:
            raise ValueError("explicit_account_required")
        if isinstance(options, NativeConnection) and (
            re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,252}", options.server_hostname) is None
            or not options.server_hostname.endswith(".snowflakecomputing.com")
        ):
            raise ValueError("explicit_snowflake_service_host_required")
        for name in (options.warehouse, options.role):
            if "." in name:
                raise ValueError("single_identifier_required")
            quote_identifier(name, "snowflake")
        if set(connection.credential_refs) != (
            {"token"} if options.mode == "native" else {"username", "token"}
        ):
            raise ValueError("explicit_oauth_identity_required")
    except (TypeError, ValueError) as cause:
        raise ConfigError("connections.snowflake", "explicit_oauth_profile_required") from cause
    return options


def validate_host(options):
    if isinstance(options, NativeConnection) and (
        os.environ.get("SNOWFLAKE_HOST") != options.server_hostname
        or os.environ.get("SNOWFLAKE_ACCOUNT") != options.account
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="snowflake.service_host")


class ReadOptions(ReadBounds):
    consistency: Literal["limited"] = "limited"
    timeout_seconds: Annotated[int, Field(ge=1, le=86400)] = 30
    filters: dict[str, JsonValue] = Field(default_factory=dict)


def validate_source(source, connection):
    validate_connection(connection)
    if (
        source.connector != "snowflake"
        or source.format is not None
        or source.query is not None
        or source.location is not None
        or not isinstance(source.table, str)
        or len(source.table.split(".")) != 3
    ):
        raise ConfigError(f"sources.{source.id}", "explicit_snowflake_table_required")
    try:
        options = ReadOptions.model_validate(source.options)
        if not source.columns or any(
            "." in name
            or dtype
            not in {"int64", "float64", "decimal", "string", "boolean", "date", "timestamp"}
            for name, dtype in source.columns.items()
        ):
            raise ValueError("explicit_native_columns_required")
        statement, params = select_equal(
            source.table, list(source.columns), options.filters, "snowflake"
        )
    except (TypeError, ValueError) as cause:
        raise ConfigError(f"sources.{source.id}", "bounded_typed_table_options_required") from cause
    # Only compiler-produced SQL reaches here; identifiers cannot contain placeholders.
    return options, statement.replace("%s", "?") + f" LIMIT {options.max_rows + 1}", params


def validate_columns(description, columns):
    if description is None or [item[0] for item in description] != list(columns):
        raise FrameworkError("DATA_INVALID", path="snowflake.columns")
    physical = {
        "int64": 0,
        "decimal": 0,
        "float64": 1,
        "string": 2,
        "date": 3,
        "timestamp": 8,
        "boolean": 13,
    }
    for item, dtype in zip(description, columns.values(), strict=True):
        if (
            item[1] != physical[dtype]
            or (dtype == "int64" and item[5] != 0)
            or (dtype == "timestamp" and (type(item[5]) is not int or not 0 <= item[5] <= 6))
        ):
            raise FrameworkError("DATA_INVALID", path="snowflake.columns")


def read_table(factory, connection, source, context):
    options, statement, params = validate_source(source, connection)
    settings = validate_connection(connection)
    validate_host(settings)
    client = connect_store(factory, connection, context, timeout_seconds=options.timeout_seconds)
    cursor = None
    try:
        try:
            cursor = client.cursor()
            cursor.arraysize = min(options.batch_rows, options.max_rows + 1)
            check_context(context)
            cursor.execute(statement, params, timeout=options.timeout_seconds)
            validate_columns(cursor.description, source.columns)
            query_id = str(UUID(cursor.sfqid))
            rows, _ = fetch_bounded(cursor, options, context=context)
            frame = native_frame(rows, source.columns)
            check_context(context)
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                client.close()
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path=f"sources.{source.id}") from cause
    settings = validate_connection(connection)
    return DatasetRef(
        id=source.id,
        engine="pandas",
        materialization="memory",
        row_count=len(frame),
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in source.columns.items()],
        source_uri=f"snowflake://{settings.account}/" + "/".join(source.table.split(".")),
        source_version=json.dumps(
            {"mode": settings.mode, "consistency": "statement", "query_id": query_id},
            sort_keys=True,
            separators=(",", ":"),
        ),
    ).with_handle(frame)


def connect_external(options, secrets, *, timeout_seconds):
    from gmldf.core.config import ConnectionSpec

    selected = validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )
    validate_host(selected)
    import snowflake.connector

    identity = {"user": secrets["username"].reveal()} if selected.mode == "external" else {}
    return snowflake.connector.connect(
        account=selected.account,
        host=selected.server_hostname
        if isinstance(selected, NativeConnection)
        else selected.account + ".snowflakecomputing.com",
        **identity,
        token=secrets["token"].reveal(),
        warehouse=selected.warehouse,
        role=selected.role,
        authenticator="oauth",
        paramstyle="qmark",
        autocommit=False,
        login_timeout=timeout_seconds,
        query_timeout=timeout_seconds,
        request_timeout=timeout_seconds,
        connect_timeout=timeout_seconds,
        retry_timeout=timeout_seconds,
        retry_max_attempts=1,
        client_prefetch_threads=1,
        client_memory_limit=16,
        client_session_keep_alive=False,
        client_store_temporary_credential=False,
        client_out_of_band_telemetry_enabled=False,
        disable_query_context_cache=True,
        tls_skip_verify=False,
        min_tls_version="tls12",
        session_parameters={"TIMEZONE": "UTC", "STATEMENT_TIMEOUT_IN_SECONDS": timeout_seconds},
    )


DEPENDENCIES = {
    "snowflake-connector-python": "5.2.0",
    "protobuf": "6.33.6",
    "cryptography": "50.0.2",
    "cffi": "2.1.1",
    "pycparser": "3.12",
    "pytz": "2026.6",
    "tomlkit": "0.15.3",
}


class SnowflakeReader:
    from gmldf.core.capabilities import Capability
    from gmldf.core.runtime_profiles import PANDAS_LOCAL

    capabilities = (
        Capability(
            id="pandas_snowflake_table_read_external",
            operation="read",
            engine="pandas",
            profile="local",
            connector="snowflake",
            status="planned",
            install_extra="snowflake",
            dependencies={**PANDAS_LOCAL, **DEPENDENCIES},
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
        return read_table(connect_external, self._connections[source.connection], source, context)
