"""Offline SQL Server/DB-API contracts; no driver or server certification."""

import sys
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_object_store import context

from gmldf.core.config import ConfigError, ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import Secret
from gmldf.data_io.sqlserver import connect_sqlserver, read_table, validate_connection


def connection():
    return ConnectionSpec(
        options={"server": "db.example.test", "database": "isolated"},
        credential_refs={"username": "db_user", "password": "db_password"},
    )


@pytest.mark.parametrize(
    "values",
    [
        {"options": {"server": "db;Encrypt=no", "database": "isolated"}},
        {
            "options": {
                "server": "db.example.test",
                "database": "isolated",
                "trust_server_certificate": True,
            }
        },
        {"options": {"server": "db.example.test", "database": "isolated"}},
    ],
)
def test_invalid_transport_or_identity_is_rejected_offline(values):
    with pytest.raises(ConfigError):
        validate_connection(ConnectionSpec.model_validate(values))


def test_connection_escapes_secret_fields_and_requires_tls_without_global_changes(monkeypatch):
    calls = []
    native = SimpleNamespace(timeout=0)

    def connect(text, **kwargs):
        calls.append((text, kwargs))
        return native

    monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(connect=connect))
    actual = connect_sqlserver(
        connection().options,
        {"username": Secret("test-user"), "password": Secret("a};Encrypt=no;{")},
        timeout_seconds=2,
    )
    text, kwargs = calls[0]
    assert "Encrypt=yes;TrustServerCertificate=no;" in text
    assert "PWD={a}};Encrypt=no;{}" in text
    assert kwargs == {"autocommit": False, "readonly": True, "timeout": 2}
    assert actual is native and native.timeout == 2


class Cursor:
    def __init__(self, rows):
        self.rows = list(rows)
        self.description = [("id",), ("amount",), ("label",)]
        self.closed, self.calls = False, []

    def execute(self, statement, parameters):
        self.calls.append((statement, parameters))

    def fetchmany(self, count):
        batch, self.rows = self.rows[:count], self.rows[count:]
        return batch

    def close(self):
        self.closed = True


class Database:
    def __init__(self, rows):
        self.native_cursor = Cursor(rows)
        self.rolled_back = self.closed = False

    def cursor(self):
        return self.native_cursor

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def source(**changes):
    return SourceSpec.model_validate(
        {
            "id": "raw",
            "connector": "sqlserver",
            "connection": "db",
            "table": "dbo.items",
            "columns": {"id": "int64", "amount": "decimal", "label": "string"},
            "options": {
                "max_rows": 10,
                "max_bytes": 10000,
                "consistency": "limited",
                "filters": {"label": "λ';DROP TABLE x;--"},
            },
            **changes,
        }
    )


def test_typed_bounded_read_preserves_values_and_records_limited_snapshot(tmp_path):
    database = Database([(1, Decimal("123.450"), "λ"), (2, None, None)])
    dataset = read_table(
        lambda *args, **kwargs: database,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert database.closed and database.rolled_back and database.native_cursor.closed
    assert dataset.handle["amount"].tolist() == [Decimal("123.450"), None]
    assert str(dataset.handle["id"].dtype) == "Int64"
    assert dataset.handle["label"].iloc[0] == "λ"
    assert '"consistency":"limited"' in dataset.source_version
    statement, parameters = database.native_cursor.calls[0]
    assert "DROP" not in statement and parameters == ("λ';DROP TABLE x;--",)


def test_read_limit_and_type_failures_close_owned_resources(tmp_path):
    for rows, options, code in [
        (
            [(1, Decimal("1"), "λ")],
            {"max_rows": 10, "max_bytes": 1, "consistency": "limited"},
            "RESOURCE_LIMIT",
        ),
        ([("wrong", Decimal("1"), "λ")], source().options, "DATA_INVALID"),
    ]:
        database = Database(rows)
        with pytest.raises(FrameworkError) as error:
            read_table(
                lambda *args, **kwargs: database,
                connection(),
                source(options=options),
                context(tmp_path, credential_resolver=lambda ref: "secret"),
            )
        assert error.value.error.code == code
        assert database.closed and database.rolled_back and database.native_cursor.closed


def test_empty_result_retains_declared_nullable_native_schema(tmp_path):
    database = Database([])
    dataset = read_table(
        lambda *args, **kwargs: database,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert dataset.row_count == 0 and list(dataset.handle.columns) == ["id", "amount", "label"]
    assert str(dataset.handle["id"].dtype) == "Int64"
    assert str(dataset.handle["label"].dtype) == "string"
    assert database.closed


@pytest.mark.parametrize(
    "changes",
    [
        {"query": "SELECT 1;DROP TABLE items"},
        {"table": "items;DROP TABLE items"},
        {"columns": {"x": "unknown"}},
    ],
)
def test_invalid_sources_never_resolve_credentials_or_create_connection(tmp_path, changes):
    def forbidden(*args, **kwargs):
        pytest.fail("offline-invalid source touched credentials or driver")

    with pytest.raises(ConfigError):
        read_table(
            forbidden,
            connection(),
            source(**changes),
            context(tmp_path, credential_resolver=forbidden),
        )


def test_native_values_preserve_dates_and_reject_lossy_or_nonfinite_coercion():
    from datetime import date, datetime

    from gmldf.data_io.sqlserver import native_frame

    columns = {"day": "date", "instant": "timestamp", "flag": "boolean", "fraction": "float64"}
    frame = native_frame([(date(2026, 1, 1), datetime(2026, 1, 1), True, 1.25)], columns)
    assert frame["day"].iloc[0] == date(2026, 1, 1)
    assert str(frame["flag"].dtype) == "boolean" and str(frame["fraction"].dtype) == "Float64"
    for rows, schema in [
        ([(True,)], {"x": "int64"}),
        ([("1",)], {"x": "int64"}),
        ([(Decimal("1.1"),)], {"x": "float64"}),
        ([(float("inf"),)], {"x": "float64"}),
        ([(Decimal("NaN"),)], {"x": "decimal"}),
    ]:
        with pytest.raises(FrameworkError):
            native_frame(rows, schema)


def test_cancellation_stops_between_fetch_batches_after_cleanup(tmp_path):
    database = Database([(1, Decimal("1"), "λ")])
    state = {"cancelled": False}

    def fetch(count):
        assert not state["cancelled"], "cancelled read fetched another batch"
        state["cancelled"] = True
        return [(1, Decimal("1"), "λ")]

    database.native_cursor.fetchmany = fetch
    with pytest.raises(FrameworkError) as error:
        read_table(
            lambda *args, **kwargs: database,
            connection(),
            source(),
            context(
                tmp_path,
                credential_resolver=lambda ref: "secret",
                cancelled=lambda: state["cancelled"],
            ),
        )
    assert error.value.error.code == "RESOURCE_LIMIT"
    assert database.closed and database.rolled_back and database.native_cursor.closed


def test_unknown_nullable_schema_is_preserved_on_empty_result(tmp_path):
    database = Database([])
    dataset = read_table(
        lambda *args, **kwargs: database,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert all(column.nullable for column in dataset.columns)


def test_public_sqlserver_selection_rejects_unverified_profile_before_identity(tmp_path):
    from gmldf.core.config import validate_config
    from gmldf.data_io.sqlserver import SQLServerReader
    from gmldf.execution.local import _providers

    config = validate_config(
        {
            "schema_version": 1,
            "name": "sqlread",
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
    reader = _providers(config).readers["sqlserver"]
    assert isinstance(reader, SQLServerReader)

    def forbidden(*args, **kwargs):
        pytest.fail("unverified SQL Server accessed identity")

    with pytest.raises(FrameworkError) as error:
        reader.read(config.sources[0], context(tmp_path, credential_resolver=forbidden))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
