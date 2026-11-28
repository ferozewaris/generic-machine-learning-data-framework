"""Planned Oracle DML publication; existing targets and ledger are operator-owned."""

from contextlib import closing
from decimal import Decimal, localcontext
from typing import Annotated
from urllib.parse import quote

from pydantic import Field

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import WriteReceipt
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import check_context, connect_store
from gmldf.data_io.oracle import validate_connection
from gmldf.data_io.sql import (
    WriteIdentity,
    prepare_rows,
    publish_transaction,
    quote_identifier,
    table_payload_checksum,
)


def _integer(value, minimum, maximum):
    if type(value) is int:
        valid = minimum <= value <= maximum
    elif isinstance(value, Decimal):
        valid = (
            value.is_finite() and minimum <= value <= maximum and value.to_integral_value() == value
        )
    else:
        valid = False
    if not valid:
        raise ConfigError("oracle.metadata", "bounded_integral_value_required")
    return int(value)


class OracleTransaction:
    def __init__(self, database, cursor, ledger):
        if not isinstance(ledger, str) or len(ledger.split(".")) != 2:
            raise ConfigError("oracle.ledger", "explicit_owner_and_table_required")
        self.database, self.cursor = database, cursor
        self.ledger = quote_identifier(ledger, "oracle")

    def begin(self):
        self.cursor.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")

    def claim(self, key, fingerprint):
        self.cursor.execute(
            f'SELECT "FINGERPRINT", "ROW_COUNT" FROM {self.ledger} WHERE "WRITE_KEY" = :1 FOR UPDATE',
            (key,),
            fetch_decimals=True,
        )
        row = self.cursor.fetchone()
        if row is not None:
            if row[0] != fingerprint:
                raise ConfigError("oracle.ledger", "changed_write_identity")
            return _integer(row[1], 0, 2**63 - 1)
        self.cursor.execute(
            f'INSERT INTO {self.ledger} ("WRITE_KEY", "FINGERPRINT", "ROW_COUNT") VALUES (:1, :2, NULL)',
            (key, fingerprint),
        )
        return None

    def finish(self, key, row_count):
        self.cursor.execute(
            f'UPDATE {self.ledger} SET "ROW_COUNT" = :1 WHERE "WRITE_KEY" = :2', (row_count, key)
        )
        if self.cursor.rowcount != 1:
            raise ConfigError("oracle.ledger", "lost_write_identity")

    def commit(self):
        self.database.commit()

    def rollback(self):
        self.database.rollback()


class WriteOptions(Spec):
    ledger: str
    max_rows: Annotated[int, Field(ge=1)]
    max_bytes: Annotated[int, Field(ge=1)]
    timeout_seconds: Annotated[float, Field(gt=0, le=(2**32 - 1) / 1000)] = 30.0


def validate_sink(sink):
    if sink.connector != "oracle" or sink.mode != "append":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"outputs.{sink.id}.mode")
    try:
        options = WriteOptions.model_validate(sink.options)
        for name in (sink.table, options.ledger):
            if not isinstance(name, str) or len(name.split(".")) != 2:
                raise ValueError("explicit_owner_and_table_required")
            quote_identifier(name, "oracle")
        if (
            sink.table.lower() == options.ledger.lower()
            or sink.location is not None
            or sink.format is not None
        ):
            raise ValueError("separate_business_table_and_ledger_required")
    except (ValueError, TypeError) as cause:
        raise ConfigError(f"outputs.{sink.id}", "bounded_append_and_ledger_required") from cause
    return options


def _schema(cursor, table, columns, rows):
    import oracledb as db

    cursor.arraysize, cursor.prefetchrows = min(1000, len(columns) + 1), 0
    cursor.execute(
        "SELECT COLUMN_NAME, DATA_TYPE, DATA_PRECISION, DATA_SCALE, NULLABLE, CHAR_LENGTH, VIRTUAL_COLUMN, DEFAULT_ON_NULL FROM ALL_TAB_COLUMNS WHERE OWNER = :1 AND TABLE_NAME = :2 ORDER BY COLUMN_ID",
        tuple(table.split(".")),
        fetch_decimals=True,
    )
    metadata = cursor.fetchmany(len(columns) + 1)
    if [item[0] for item in metadata] != list(columns):
        raise FrameworkError("DATA_INVALID", path="oracle.schema")
    bindings = []
    for index, (item, dtype) in enumerate(zip(metadata, columns.values(), strict=True)):
        _, native, precision, scale, nullable, width, virtual, default_on_null = item
        if virtual != "NO" or default_on_null != "NO":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="oracle.generated_columns")
        values = [row[index] for row in rows if row[index] is not None]
        if nullable != "Y" and len(values) != len(rows):
            raise FrameworkError("DATA_INVALID", path="oracle.nullability")
        if dtype in {"int64", "decimal"} and native == "NUMBER":
            precision, scale = _integer(precision, 1, 38), _integer(scale, 0, 38)
            if scale > precision or dtype == "int64" and scale != 0:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="oracle.number_schema")
            with localcontext() as numeric:
                numeric.prec = 80
                for value in values:
                    value = Decimal(value)
                    if (
                        abs(value) >= Decimal(10) ** (precision - scale)
                        or value.quantize(Decimal(1).scaleb(-scale)) != value
                    ):
                        raise FrameworkError("DATA_INVALID", path="oracle.number_precision")
            bindings.append(db.DB_TYPE_NUMBER)
        elif dtype == "string" and native == "NVARCHAR2":
            width = _integer(width, 1, 32767)
            if any(len(value.encode("utf-16-le")) // 2 > width for value in values):
                raise FrameworkError("DATA_INVALID", path="oracle.string_length")
            bindings.append(db.DB_TYPE_NVARCHAR)
        elif dtype == "float64" and native == "BINARY_DOUBLE":
            bindings.append(db.DB_TYPE_BINARY_DOUBLE)
        elif dtype == "boolean" and native == "BOOLEAN":
            bindings.append(db.DB_TYPE_BOOLEAN)
        elif dtype in {"date", "timestamp"} and native == "DATE":
            bindings.append(db.DB_TYPE_DATE)
        else:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="oracle.column_types")
    return bindings


def write_table(factory, connection, dataset, sink, context):
    options = validate_sink(sink)
    settings = validate_connection(connection)
    uri = f"oracle://{settings.host}:{settings.port}/{quote(settings.service_name, safe='')}/{quote(sink.table, safe='')}"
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
        rows, columns = prepare_rows(dataset, options, context)
        projected = ", ".join(quote_identifier(name, "oracle") for name in columns)
        for index, column in enumerate(dataset.columns):
            for row in rows:
                value = row[index]
                if (
                    value is None
                    and not column.nullable
                    or column.dtype == "string"
                    and value == ""
                    or column.dtype == "timestamp"
                    and value is not None
                    and value.microsecond
                ):
                    raise FrameworkError("DATA_INVALID", path="oracle.values")
        checksum = table_payload_checksum(dataset, rows)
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
            tx = OracleTransaction(database, cursor, options.ledger)

            def write(transaction):
                check_context(context)
                with closing(database.cursor()) as business:
                    bindings = _schema(business, sink.table, columns, rows)
                    if rows:
                        business.setinputsizes(*bindings)
                        markers = ", ".join(f":{index + 1}" for index in range(len(columns)))
                        business.executemany(
                            f"INSERT INTO {quote_identifier(sink.table, 'oracle')} ({projected}) VALUES ({markers})",
                            rows,
                        )
                    check_context(context)
                return len(rows)

            try:
                receipt = publish_transaction(tx, sink, uri, identity, write).model_copy(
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


class OracleWriter:
    from gmldf.core.capabilities import Capability
    from gmldf.data_io.oracle import OracleReader

    capabilities = (
        Capability(
            id="pandas_oracle_table_append",
            operation="write",
            engine="pandas",
            profile="local",
            connector="oracle",
            mode="append",
            status="planned",
            install_extra="oracle",
            dependencies=OracleReader.capabilities[0].dependencies,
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
        from gmldf.data_io.oracle import connect_oracle

        self.validate(sink, context)
        return write_table(
            connect_oracle, self._connections[sink.connection], dataset, sink, context
        )
