"""Explicit external SQL and caller-owned native Spark Databricks table access."""

import json
import math
import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, JsonValue

from gmldf.core.config import ConfigError, ConnectionSpec, Spec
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
    server_hostname: str
    http_path: str


class NativeConnection(Spec):
    mode: Literal["native"]
    server_hostname: str


def validate_connection(connection, *, mode):
    try:
        model = {"external": ExternalConnection, "native": NativeConnection}[mode]
        options = model.model_validate(connection.options)
        if re.fullmatch(
            r"[a-z0-9][a-z0-9.-]*", options.server_hostname
        ) is None or not options.server_hostname.endswith(
            (".cloud.databricks.com", ".azuredatabricks.net", ".gcp.databricks.com")
        ):
            raise ValueError("explicit_databricks_workspace_required")
        if mode == "external":
            if re.fullmatch(
                r"/sql/1\.0/warehouses/[A-Za-z0-9_-]{1,128}", options.http_path
            ) is None or set(connection.credential_refs) != {"access_token"}:
                raise ValueError("warehouse_path_and_token_reference_required")
        elif connection.credential_refs:
            raise ValueError("caller_session_identity_required")
    except (KeyError, TypeError, ValueError) as cause:
        raise ConfigError(
            "connections.databricks", "explicit_mode_and_supported_identity_required"
        ) from cause
    return options


def connect_external(options, secrets, *, timeout_seconds):
    from databricks import sql

    selected = validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets}),
        mode="external",
    )
    return sql.connect(
        server_hostname=selected.server_hostname,
        http_path=selected.http_path,
        access_token=secrets["access_token"].reveal(),
        use_sea=True,
        use_kernel=False,
        use_inline_params=False,
        use_cloud_fetch=False,
        enable_telemetry=False,
        _disable_pandas=True,
        _socket_timeout=timeout_seconds,
        _retry_stop_after_attempts_count=1,
        _retry_stop_after_attempts_duration=max(1.0, min(timeout_seconds, 86400.0)),
        _tls_no_verify=False,
        _tls_verify_hostname=True,
        _enable_ssl=True,
        session_configuration={
            "TIMEZONE": "UTC",
            "ANSI_MODE": "TRUE",
            "STATEMENT_TIMEOUT": str(max(1, math.ceil(timeout_seconds))),
        },
    )


class ExternalReadOptions(ReadBounds):
    consistency: Literal["repeatable"] = "repeatable"
    version: Annotated[int, Field(ge=0, le=2**63 - 1)]
    timeout_seconds: Annotated[float, Field(gt=0, le=172800)] = 30.0
    filters: dict[str, JsonValue] = Field(default_factory=dict)


def validate_external_source(source, connection):
    validate_connection(connection, mode="external")
    if (
        source.connector != "databricks"
        or source.format != "delta"
        or source.location is not None
        or source.query is not None
        or not isinstance(source.table, str)
        or len(source.table.split(".")) != 3
    ):
        raise ConfigError(f"sources.{source.id}", "explicit_versioned_delta_table_required")
    try:
        options = ExternalReadOptions.model_validate(source.options)
        if not source.columns or any(
            "." in name
            or dtype
            not in {"int64", "float64", "string", "boolean", "decimal", "date", "timestamp"}
            for name, dtype in source.columns.items()
        ):
            raise ValueError("explicit_supported_columns_required")
        statement, parameters = select_equal(
            source.table, list(source.columns), options.filters, "databricks"
        )
        if (
            len(parameters) > 255
            or len(json.dumps(parameters, ensure_ascii=False, allow_nan=False).encode()) > 1024**2
        ):
            raise ValueError("native_parameter_limits_exceeded")
    except (TypeError, ValueError) as cause:
        raise ConfigError(
            f"sources.{source.id}.options", "bounded_native_query_options_required"
        ) from cause
    table = quote_identifier(source.table, "databricks")
    statement = statement.replace(
        " FROM " + table, " FROM " + table + f" VERSION AS OF {options.version}", 1
    )
    return options, table, statement, parameters


def delta_table_id(description, row):
    try:
        if not description or row is None or len(description) != len(row):
            raise ValueError("single_table_metadata_required")
        names = [item[0].lower() for item in description]
        if len(set(names)) != len(names):
            raise ValueError("unique_metadata_fields_required")
        metadata = dict(zip(names, row, strict=True))
        if metadata.get("format") != "delta":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="databricks.table_format")
        if not isinstance(metadata.get("id"), str):
            raise ValueError("native_delta_id_required")
        return str(UUID(metadata["id"]))
    except FrameworkError:
        raise
    except (TypeError, ValueError, AttributeError) as cause:
        raise FrameworkError("DATA_INVALID", path="databricks.table_metadata") from cause


def read_external(factory, connection, source, context):
    options, table, statement, parameters = validate_external_source(source, connection)
    client = connect_store(factory, connection, context, timeout_seconds=options.timeout_seconds)
    cursor = None
    try:
        try:
            cursor = client.cursor(
                arraysize=min(options.batch_rows, options.max_rows + 1),
                buffer_size_bytes=min(options.max_bytes, 1024**2),
                row_limit=options.max_rows + 1,
            )
            check_context(context)
            cursor.execute("DESCRIBE DETAIL " + table)
            table_id = delta_table_id(cursor.description, cursor.fetchone())
            check_context(context)
            cursor.execute(statement, parameters)
            if cursor.description is None or [item[0] for item in cursor.description] != list(
                source.columns
            ):
                raise FrameworkError("DATA_INVALID", path=f"sources.{source.id}.columns")
            rows, _ = fetch_bounded(cursor, options, version=str(options.version), context=context)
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
    settings = validate_connection(connection, mode="external")
    return DatasetRef(
        id=source.id,
        engine="pandas",
        materialization="memory",
        row_count=len(frame),
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in source.columns.items()],
        source_uri=f"databricks://{settings.server_hostname}/" + "/".join(source.table.split(".")),
        source_version=json.dumps(
            {
                "mode": "external",
                "format": "delta",
                "table_id": table_id,
                "version": options.version,
                "consistency": "version",
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    ).with_handle(frame)


class NativeReadOptions(Spec):
    version: Annotated[int, Field(ge=0, le=2**63 - 1)]


def validate_native_source(source, connection):
    validate_connection(connection, mode="native")
    if (
        source.connector != "databricks"
        or source.format != "delta"
        or source.location is not None
        or source.query is not None
        or not isinstance(source.table, str)
        or len(source.table.split(".")) != 3
    ):
        raise ConfigError(f"sources.{source.id}", "explicit_versioned_delta_table_required")
    try:
        options = NativeReadOptions.model_validate(source.options)
        if not source.columns or any(
            "." in name
            or dtype not in {"int64", "float64", "string", "boolean", "date", "timestamp"}
            for name, dtype in source.columns.items()
        ):
            raise ValueError("explicit_native_spark_types_required")
        table = quote_identifier(source.table, "databricks")
        for name in source.columns:
            quote_identifier(name, "databricks")
    except (TypeError, ValueError) as cause:
        raise ConfigError(
            f"sources.{source.id}", "explicit_native_spark_options_required"
        ) from cause
    return options, table


def native_session(connection, context):
    from pyspark.sql import SparkSession

    settings = validate_connection(connection, mode="native")
    check_context(context)
    session = context.engine_session
    if not isinstance(session, SparkSession):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.engine_session")
    try:
        if session.conf.get("spark.databricks.workspaceUrl") != settings.server_hostname:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="databricks.workspace")
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="databricks.workspace") from cause
    return session, settings


def read_native(connection, source, context):
    from gmldf.data_io.spark_frames import native_columns

    options, table = validate_native_source(source, connection)
    session, settings = native_session(connection, context)
    try:
        detail = session.sql("DESCRIBE DETAIL " + table).first()
        if detail is None:
            raise FrameworkError("DATA_INVALID", path="databricks.table_metadata")
        metadata = detail.asDict()
        table_id = delta_table_id([(name,) for name in metadata], list(metadata.values()))
        check_context(context)
        frame = (
            session.read.option("versionAsOf", options.version)
            .table(table)
            .select(*[quote_identifier(name, "databricks") for name in source.columns])
        )
        columns = native_columns(frame, source.columns, path=f"sources.{source.id}.columns")
        check_context(context)
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path=f"sources.{source.id}") from cause
    return DatasetRef(
        id=source.id,
        engine="spark",
        materialization="table",
        row_count=None,
        columns=columns,
        source_uri=f"databricks://{settings.server_hostname}/" + "/".join(source.table.split(".")),
        source_version=json.dumps(
            {
                "mode": "native",
                "format": "delta",
                "table_id": table_id,
                "version": options.version,
                "consistency": "version",
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    ).with_handle(frame)


SQL_DEPENDENCIES = {
    "databricks-sql-connector": "4.10.0",
    "lz4": "4.4.5",
    "oauthlib": "4.0.1",
    "openpyxl": "3.1.5",
    "et-xmlfile": "2.0.0",
    "pandas": "3.1.1",
    "numpy": "2.4.6",
    "python-dateutil": "2.9.0.post0",
    "six": "1.17.0",
    "pybreaker": "1.4.1",
    "pyjwt": "2.15.1",
    "requests": "2.34.2",
    "charset-normalizer": "3.5.3",
    "idna": "3.20",
    "urllib3": "2.8.0",
    "certifi": "2026.11.20",
    "thrift": "0.25.0",
}


class DatabricksSQLReader:
    from gmldf.core.capabilities import Capability
    from gmldf.core.runtime_profiles import PANDAS_LOCAL

    capabilities = (
        Capability(
            id="pandas_databricks_delta_read_external",
            operation="read",
            engine="pandas",
            profile="local",
            connector="databricks",
            format="delta",
            status="planned",
            install_extra="databricks",
            dependencies={**PANDAS_LOCAL, **SQL_DEPENDENCIES},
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
        validate_external_source(source, self._connections[source.connection])

    def read(self, source, context):
        self.validate(source, context)
        return read_external(
            connect_external, self._connections[source.connection], source, context
        )


class DatabricksSparkReader:
    from gmldf.core.capabilities import Capability

    capabilities = (
        Capability(
            id="spark_databricks_delta_read_native",
            operation="read",
            engine="spark",
            profile="local",
            connector="databricks",
            format="delta",
            status="planned",
            install_extra="spark",
            dependencies={"pyspark": "4.3.0", "py4j": "0.10.9.9"},
        ),
    )

    def __init__(self, connections):
        self._connections = connections

    def validate(self, source, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="spark",
                profile="local",
                connector=source.connector,
                format=source.format,
            ),
            allowed=context.allowed_capabilities,
            path=f"sources.{source.id}.connector",
        )
        if source.connection not in self._connections:
            raise ConfigError(f"sources.{source.id}.connection", "named_connection_required")
        validate_native_source(source, self._connections[source.connection])
        native_session(self._connections[source.connection], context)

    def read(self, source, context):
        self.validate(source, context)
        return read_native(self._connections[source.connection], source, context)
