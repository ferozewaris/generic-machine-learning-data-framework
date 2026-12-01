"""Oracle Thin API and fake-cursor contracts; no database compatibility claim."""

import ssl
from decimal import Decimal
from types import SimpleNamespace

import oracledb
import pytest
from test_object_store import context
from test_sqlserver_read import Database

from gmldf.core.config import ConfigError, ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import Secret
from gmldf.data_io.oracle import connect_oracle, read_table, validate_connection


def connection():
    return ConnectionSpec(
        options={"host": "db.example.test", "service_name": "testpdb"},
        credential_refs={"username": "db_user", "password": "db_password"},
    )


def test_native_connect_params_enforce_tcps_and_owned_certificate_validation(monkeypatch):
    calls = []
    native = SimpleNamespace(call_timeout=0, autocommit=True)
    defaults = oracledb.defaults.fetch_decimals

    def connect(**kwargs):
        params = oracledb.ConnectParams(**kwargs)
        assert params.protocol == "tcps" and params.ssl_server_dn_match is True
        calls.append(kwargs)
        return native

    monkeypatch.setattr(oracledb, "connect", connect)
    actual = connect_oracle(
        connection().options,
        {"username": Secret("user"), "password": Secret("secret")},
        timeout_seconds=2.5,
    )
    options = calls[0]
    assert options["ssl_context"].verify_mode == ssl.CERT_REQUIRED
    assert options["ssl_context"].check_hostname and options["retry_count"] == 0
    assert options["tcp_connect_timeout"] == 2.5
    assert actual is native and native.call_timeout == 2500 and native.autocommit is False
    assert oracledb.defaults.fetch_decimals is defaults


@pytest.mark.parametrize(
    "values",
    [
        {"options": {}},
        {"options": {"host": "host;unsafe", "service_name": "test"}},
        {"options": {"host": "db.example.test", "service_name": "test", "protocol": "tcp"}},
        {
            "options": {"host": "db.example.test", "service_name": "test"},
            "credential_refs": {"password": "secret"},
        },
    ],
)
def test_connection_rejects_unsupported_identity_or_transport_offline(values):
    with pytest.raises(ConfigError):
        validate_connection(ConnectionSpec.model_validate(values))


class OracleCursor:
    def __init__(self, rows):
        self.rows, self.calls, self.closed = list(rows), [], False
        self.description = [
            ("ID", oracledb.DB_TYPE_NUMBER),
            ("AMOUNT", oracledb.DB_TYPE_NUMBER),
            ("LABEL", oracledb.DB_TYPE_NVARCHAR),
        ]

    def execute(self, sql, parameters=(), **kwargs):
        self.calls.append((sql, parameters, kwargs))

    def fetchmany(self, count):
        rows, self.rows = self.rows[:count], self.rows[count:]
        return rows

    def close(self):
        self.closed = True


def source(**changes):
    return SourceSpec.model_validate(
        {
            "id": "raw",
            "connector": "oracle",
            "connection": "db",
            "table": "TEST.ITEMS",
            "columns": {"ID": "int64", "AMOUNT": "decimal", "LABEL": "string"},
            "options": {
                "max_rows": 10,
                "max_bytes": 10000,
                "consistency": "limited",
                "filters": {"LABEL": "λ';DROP TABLE x;--"},
            },
            **changes,
        }
    )


def database(rows):
    native = Database([])
    native.native_cursor = OracleCursor(rows)
    return native


def test_read_preserves_decimal_values_and_binds_parameters_without_global_fetch_changes(tmp_path):
    native = database(
        [(Decimal("1"), Decimal("12345678901234567890.12345"), "λ"), (Decimal("2"), None, None)]
    )
    result = read_table(
        lambda *args, **kwargs: native,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert result.handle["ID"].tolist() == [1, 2]
    assert result.handle["AMOUNT"].iloc[0] == Decimal("12345678901234567890.12345")
    assert result.handle["LABEL"].iloc[0] == "λ"
    assert '"consistency":"limited"' in result.source_version
    cursor = native.native_cursor
    assert cursor.calls[0][0] == "SET TRANSACTION READ ONLY"
    sql, parameters, options = cursor.calls[1]
    assert "DROP" not in sql and ":1" in sql and parameters == ("λ';DROP TABLE x;--",)
    assert options == {"fetch_decimals": True, "fetch_lobs": True}
    assert cursor.prefetchrows == 0 and cursor.arraysize <= 11
    assert cursor.closed and native.closed and native.rolled_back


def test_schema_and_row_limit_failures_clean_up_without_lob_materialization(tmp_path):
    for rows, columns, expected in [
        ([(Decimal("1.1"), Decimal("1"), "λ")], source().columns, "DATA_INVALID"),
        ([(Decimal("1"), Decimal("1"), "λ")], source().columns, "RESOURCE_LIMIT"),
    ]:
        native = database(rows)
        options = (
            source().options
            if expected == "DATA_INVALID"
            else {"max_rows": 10, "max_bytes": 1, "consistency": "limited"}
        )
        with pytest.raises(FrameworkError) as failure:
            read_table(
                lambda *args, **kwargs: native,
                connection(),
                source(columns=columns, options=options),
                context(tmp_path, credential_resolver=lambda ref: "secret"),
            )
        assert failure.value.error.code == expected
        assert native.closed and native.rolled_back and native.native_cursor.closed


def test_integer_bounds_are_checked_before_native_conversion(tmp_path):
    class HugeInteger(Decimal):
        def __int__(self):
            pytest.fail("out-of-range Oracle number was materialized as a Python integer")

    native = database([(HugeInteger("1e1000000"), Decimal("1"), "λ")])
    with pytest.raises(FrameworkError) as error:
        read_table(
            lambda *args, **kwargs: native,
            connection(),
            source(),
            context(tmp_path, credential_resolver=lambda ref: "secret"),
        )
    assert error.value.error.code == "DATA_INVALID" and native.closed


def test_oracle_date_and_logical_timestamp_are_preserved(tmp_path):
    from datetime import date, datetime

    native = database([])
    native.native_cursor.description = [
        ("DAY", oracledb.DB_TYPE_DATE),
        ("INSTANT", oracledb.DB_TYPE_DATE),
    ]
    native.native_cursor.rows = [(datetime(2026, 1, 1), datetime(2026, 1, 1, 12, 30, 45))]
    selected = source(
        columns={"DAY": "date", "INSTANT": "timestamp"},
        options={"max_rows": 10, "max_bytes": 1000, "consistency": "limited"},
    )
    result = read_table(
        lambda *args, **kwargs: native,
        connection(),
        selected,
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert result.handle["DAY"].iloc[0] == date(2026, 1, 1)
    assert result.handle["INSTANT"].iloc[0].to_pydatetime() == datetime(2026, 1, 1, 12, 30, 45)


@pytest.mark.parametrize("datatype", [oracledb.DB_TYPE_CLOB, oracledb.DB_TYPE_TIMESTAMP])
def test_unsupported_or_lossy_types_are_rejected_before_fetch(tmp_path, datatype):
    native = database([])
    native.native_cursor.description = [("VALUE", datatype)]

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported column fetched/materialized values")

    native.native_cursor.fetchmany = forbidden
    with pytest.raises(FrameworkError) as error:
        read_table(
            lambda *args, **kwargs: native,
            connection(),
            source(
                columns={"VALUE": "string" if datatype == oracledb.DB_TYPE_CLOB else "timestamp"}
            ),
            context(tmp_path, credential_resolver=lambda ref: "secret"),
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED" and native.closed


def test_public_oracle_provider_stays_planned_before_identity(tmp_path):
    from gmldf.core.config import validate_config
    from gmldf.data_io.oracle import OracleReader
    from gmldf.execution.local import _providers

    config = validate_config(
        {
            "schema_version": 1,
            "name": "oracle_read",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {"db": connection().model_dump()},
            "sources": [source().model_dump()],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "raw",
                    "connector": "csv",
                    "location": "result.csv",
                    "options": {"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
                }
            ],
        }
    )
    reader = _providers(config).readers["oracle"]
    assert isinstance(reader, OracleReader)
    with pytest.raises(FrameworkError) as error:
        reader.read(config.sources[0], context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert all(cap.status == "planned" for cap in reader.capabilities)


def test_invalid_table_and_raw_query_reject_before_credentials(tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("offline-invalid Oracle source touched identity or database")

    for changes in [{"table": "database.schema.table"}, {"query": "SELECT 1; DROP TABLE items"}]:
        with pytest.raises(ConfigError):
            read_table(
                forbidden,
                connection(),
                source(**changes),
                context(tmp_path, credential_resolver=forbidden),
            )
