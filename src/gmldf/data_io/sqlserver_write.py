"""Planned, bounded new-table SQL Server publication with a durable operator ledger."""

import hashlib
import json
from decimal import Decimal, localcontext
from itertools import islice
from typing import Annotated
from urllib.parse import quote

from pydantic import Field, model_validator

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import WriteReceipt
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.sql import (
    ReadBounds,
    WriteIdentity,
    fetch_bounded,
    publish_transaction,
    quote_identifier,
)
from gmldf.data_io.sqlserver import (
    SQLServerTransaction,
    connect_sqlserver,
    native_frame,
    validate_connection,
)


class DecimalType(Spec):
    precision: Annotated[int, Field(ge=1, le=38)]
    scale: Annotated[int, Field(ge=0, le=38)]

    @model_validator(mode="after")
    def valid_scale(self):
        if self.scale > self.precision:
            raise ValueError("scale_exceeds_precision")
        return self


class WriteOptions(Spec):
    ledger: str
    max_rows: Annotated[int, Field(ge=1)]
    max_bytes: Annotated[int, Field(ge=1)]
    timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    decimals: dict[str, DecimalType] = Field(default_factory=dict)


def validate_sink(sink):
    if sink.connector != "sqlserver" or sink.mode != "error_if_exists":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"outputs.{sink.id}.mode")
    try:
        options = WriteOptions.model_validate(sink.options)
        for name in (sink.table, options.ledger):
            if not isinstance(name, str) or len(name.split(".")) != 2:
                raise ValueError("explicit_schema_and_table_required")
            quote_identifier(name, "sqlserver")
        if (
            sink.table.lower() == options.ledger.lower()
            or sink.location is not None
            or sink.format is not None
        ):
            raise ValueError("separate_business_table_and_ledger_required")
    except (ValueError, TypeError) as cause:
        raise ConfigError(f"outputs.{sink.id}", "bounded_new_table_and_ledger_required") from cause
    return options


class _FrameRows:
    def __init__(self, frame):
        self._rows = frame.itertuples(index=False, name=None)

    def fetchmany(self, count):
        import numpy as np
        import pandas as pd

        def cell(value):
            if value is None or value is pd.NA or value is pd.NaT:
                return None
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, pd.Timestamp):
                if value.nanosecond:
                    raise FrameworkError("DATA_INVALID", path="sql.timestamp_precision")
                return value.to_pydatetime()
            return value

        return [tuple(cell(value) for value in row) for row in islice(self._rows, count)]


def _prepare(dataset, options, context):
    import pandas as pd

    if dataset.engine != "pandas" or not isinstance(dataset.handle, pd.DataFrame):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    columns = {column.name: column.dtype for column in dataset.columns}
    if (
        not columns
        or list(columns) != list(dataset.handle.columns)
        or any("." in name for name in columns)
    ):
        raise FrameworkError("DATA_INVALID", path="dataset.columns")
    if dataset.row_count is not None and dataset.row_count != len(dataset.handle):
        raise FrameworkError("DATA_INVALID", path="dataset.row_count")
    if len(dataset.handle) > options.max_rows:
        raise FrameworkError("RESOURCE_LIMIT", path="sql.materialization")
    rows, _ = fetch_bounded(
        _FrameRows(dataset.handle),
        ReadBounds(max_rows=options.max_rows, max_bytes=options.max_bytes, consistency="limited"),
        context=context,
    )
    native_frame(rows, columns)
    if set(options.decimals) != {name for name, dtype in columns.items() if dtype == "decimal"}:
        raise ConfigError("outputs.decimals", "explicit_decimal_precision_and_scale_required")
    types = {
        "string": "NVARCHAR(MAX)",
        "int64": "BIGINT",
        "float64": "FLOAT(53)",
        "boolean": "BIT",
        "date": "DATE",
        "timestamp": "DATETIME2(6)",
    }
    definitions = []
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
            sql_type = f"DECIMAL({spec.precision},{spec.scale})"
        else:
            sql_type = types[dtype]
        constraint = "NULL" if nullable else "NOT NULL"
        definitions.append(f"{quote_identifier(name, 'sqlserver')} {sql_type} {constraint}")
    digest = hashlib.sha256()
    digest.update(
        json.dumps([column.model_dump() for column in dataset.columns], sort_keys=True).encode()
    )
    for row in rows:
        digest.update(
            b"\n"
            + json.dumps(
                row, default=str, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        )
    return rows, columns, definitions, "sha256:" + digest.hexdigest()


def write_table(factory, connection, dataset, sink, context):
    options = validate_sink(sink)
    settings = validate_connection(connection)
    uri = f"sqlserver://{settings.server}:{settings.port}/{quote(settings.database, safe='')}/{quote(sink.table, safe='')}"
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=uri,
        mode=sink.mode,
        commit_status="not_committed",
        retry_safety="never",
        source_version=dataset.source_version,
    )
    database = cursor = None
    try:
        rows, columns, definitions, checksum = _prepare(dataset, options, context)
        check_context(context)
        identity = WriteIdentity(
            key=context.identity.run_id + ":" + sink.id,
            payload_checksum=checksum,
            config_digest=context.identity.config_digest,
        )
        database = connect_store(
            factory, connection, context, timeout_seconds=options.timeout_seconds
        )
        try:
            cursor = database.cursor()
            transaction = SQLServerTransaction(database, cursor, options.ledger)

            def write(tx):
                table = quote_identifier(sink.table, "sqlserver")
                check_context(context)
                tx.cursor.execute(f"CREATE TABLE {table} ({', '.join(definitions)})")
                if rows:
                    projected = ", ".join(quote_identifier(name, "sqlserver") for name in columns)
                    markers = ", ".join("?" for _ in columns)
                    tx.cursor.executemany(
                        f"INSERT INTO {table} ({projected}) VALUES ({markers})", rows
                    )
                check_context(context)
                return len(rows)

            try:
                receipt = publish_transaction(transaction, sink, uri, identity, write).model_copy(
                    update={"source_version": dataset.source_version, "checksum": checksum}
                )
            except WriteFailure as cause:
                receipt = cause.receipt.model_copy(
                    update={"source_version": dataset.source_version}
                )
                raise
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                database.close()
        return receipt
    except Exception as cause:
        failure = WriteFailure(receipt)
        error = public_error(cause)
        FrameworkError.__init__(
            failure, error.code, path=f"outputs.{sink.id}", retry_safety=receipt.retry_safety
        )
        raise failure from cause


class SQLServerWriter:
    from gmldf.core.capabilities import Capability
    from gmldf.core.runtime_profiles import PANDAS_LOCAL

    capabilities = (
        Capability(
            id="pandas_sqlserver_table_write_new",
            operation="write",
            engine="pandas",
            profile="local",
            connector="sqlserver",
            mode="error_if_exists",
            status="planned",
            install_extra="sqlserver",
            dependencies={**PANDAS_LOCAL, "pyodbc": "5.5.0"},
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
        from functools import partial

        self.validate(sink, context)
        return write_table(
            partial(connect_sqlserver, readonly=False),
            self._connections[sink.connection],
            dataset,
            sink,
            context,
        )
