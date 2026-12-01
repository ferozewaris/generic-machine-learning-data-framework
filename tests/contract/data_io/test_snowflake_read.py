"""Bounded Snowflake table contracts; no account or warehouse certification."""

from datetime import datetime
from decimal import Decimal

import pytest
from test_object_store import context

from gmldf.core.config import ConfigError, ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError


def connection():
    return ConnectionSpec(
        options={
            "mode": "external",
            "account": "example-test",
            "warehouse": "TEST_WH",
            "role": "TEST_ROLE",
        },
        credential_refs={"username": "user_ref", "token": "token_ref"},
    )


def source(**changes):
    return SourceSpec.model_validate(
        {
            "id": "raw",
            "connector": "snowflake",
            "connection": "sf",
            "table": "DB.PUBLIC.ITEMS",
            "columns": {
                "ID": "int64",
                "AMOUNT": "decimal",
                "LABEL": "string",
                "HAPPENED": "timestamp",
            },
            "options": {
                "max_rows": 2,
                "max_bytes": 10000,
                "filters": {"LABEL": "λ';DROP TABLE x;--"},
            },
            **changes,
        }
    )


class Cursor:
    sfqid = "12345678-1234-5678-1234-567812345678"

    def __init__(self, rows):
        self.rows = list(rows)
        self.closed = False
        self.calls = []
        self.description = [
            ("ID", 0, None, None, 18, 0, False),
            ("AMOUNT", 0, None, None, 30, 5, True),
            ("LABEL", 2, None, None, None, None, True),
            ("HAPPENED", 8, None, None, None, 6, True),
        ]

    def execute(self, statement, params=(), **kwargs):
        self.calls.append((statement, params, kwargs))

    def fetchmany(self, count):
        rows, self.rows = self.rows[:count], self.rows[count:]
        return rows

    def close(self):
        self.closed = True


class Client:
    def __init__(self, rows):
        self.selected = Cursor(rows)
        self.closed = False

    def cursor(self):
        return self.selected

    def close(self):
        self.closed = True


def test_typed_table_read_uses_native_binds_and_statement_provenance(tmp_path):
    import json

    from gmldf.data_io.snowflake import read_table

    rows = [
        (1, Decimal("12345678901234567890.12345"), "λ", datetime(2026, 1, 1)),
        (2, None, None, None),
    ]
    client = Client(rows)
    result = read_table(
        lambda *args, **kwargs: client,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert result.handle["AMOUNT"].tolist() == [rows[0][1], None]
    assert result.row_count == 2 and result.handle["LABEL"].iloc[0] == "λ"
    sql, params, _ = client.selected.calls[-1]
    assert "DROP" not in sql and '"LABEL" = ?' in sql
    assert params == ("λ';DROP TABLE x;--",) and sql.endswith("LIMIT 3")
    provenance = json.loads(result.source_version)
    assert provenance["query_id"] == Cursor.sfqid and provenance["consistency"] == "statement"
    assert provenance["mode"] == "external" and client.closed and client.selected.closed


@pytest.mark.parametrize("rows", [[], [(1, Decimal("1.25"), "λ", datetime(2026, 1, 1))]])
def test_empty_and_nonempty_reads_preserve_declared_schema(tmp_path, rows):
    from gmldf.data_io.snowflake import read_table

    result = read_table(
        lambda *args, **kwargs: Client(rows),
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert result.row_count == len(rows) and [c.name for c in result.columns] == list(
        source().columns
    )


@pytest.mark.parametrize("mutation", ["timezone", "nanoseconds", "overflow", "missing_query_id"])
def test_unproven_types_bounds_and_provenance_reject_with_owned_cleanup(tmp_path, mutation):
    from gmldf.data_io.snowflake import read_table

    rows = [(1, Decimal("1.25"), "λ", datetime(2026, 1, 1))]
    client = Client(rows * (3 if mutation == "overflow" else 1))
    if mutation in {"timezone", "nanoseconds"}:
        client.selected.description[-1] = (
            "HAPPENED",
            7 if mutation == "timezone" else 8,
            None,
            None,
            None,
            9 if mutation == "nanoseconds" else 6,
            True,
        )
    if mutation == "missing_query_id":
        client.selected.sfqid = None
    with pytest.raises(FrameworkError):
        read_table(
            lambda *args, **kwargs: client,
            connection(),
            source(),
            context(tmp_path, credential_resolver=lambda ref: "secret"),
        )
    assert client.closed and client.selected.closed


def test_invalid_source_rejects_before_identity_or_client(tmp_path):
    from gmldf.data_io.snowflake import read_table

    def forbidden(*args, **kwargs):
        pytest.fail("invalid source reached identity/client")

    with pytest.raises(ConfigError):
        read_table(
            forbidden,
            connection(),
            source(query="SELECT * FROM x"),
            context(tmp_path, credential_resolver=forbidden),
        )


def test_sdk_factory_sets_owned_identity_native_binds_and_finite_transport(monkeypatch):
    import snowflake.connector

    from gmldf.core.secrets import Secret
    from gmldf.data_io.snowflake import connect_external

    captured = []
    monkeypatch.setattr(
        snowflake.connector, "connect", lambda **kwargs: captured.append(kwargs) or object()
    )
    connect_external(
        connection().options,
        {"username": Secret("user"), "token": Secret("token")},
        timeout_seconds=7,
    )
    params = captured[0]
    assert (
        params["account"] == "example-test"
        and params["host"] == "example-test.snowflakecomputing.com"
    )
    assert params["authenticator"] == "oauth" and params["paramstyle"] == "qmark"
    assert all(
        params[name] == 7
        for name in (
            "login_timeout",
            "query_timeout",
            "request_timeout",
            "connect_timeout",
            "retry_timeout",
        )
    )
    assert params["retry_max_attempts"] == 1
    assert (
        params["client_session_keep_alive"] is False
        and params["client_store_temporary_credential"] is False
    )
    assert params["disable_query_context_cache"] is True
    # Validate the actual installed SDK's typed config without opening a connection.
    actual = snowflake.connector.ConnectionConfig(**params)
    assert actual.paramstyle == "qmark" and actual.autocommit is False


def test_external_provider_is_planned_and_selected_before_credentials(tmp_path):
    from types import SimpleNamespace

    from gmldf.data_io.snowflake import SnowflakeReader
    from gmldf.execution.local import _data_providers

    config = SimpleNamespace(
        engine="pandas",
        kind="data",
        connections={"sf": connection()},
        sources=[source()],
        outputs=[],
    )
    reader = _data_providers(config).readers["snowflake"]
    assert isinstance(reader, SnowflakeReader) and reader.capabilities[0].status == "planned"
    with pytest.raises(FrameworkError) as error:
        reader.read(source(), context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


def native_connection():
    return ConnectionSpec(
        options={
            "mode": "native",
            "account": "xy12345.us-east-1",
            "server_hostname": "xy12345.us-east-1.snowflakecomputing.com",
            "warehouse": "TEST_WH",
            "role": "TEST_ROLE",
        },
        credential_refs={"token": "service_token"},
    )


def test_service_oauth_uses_platform_bound_hostname_without_user_credentials(monkeypatch):
    import snowflake.connector

    from gmldf.core.secrets import Secret
    from gmldf.data_io.snowflake import connect_external

    selected = native_connection()
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", selected.options["account"])
    monkeypatch.setenv("SNOWFLAKE_HOST", selected.options["server_hostname"])
    calls = []
    monkeypatch.setattr(
        snowflake.connector, "connect", lambda **kwargs: calls.append(kwargs) or object()
    )
    connect_external(selected.options, {"token": Secret("service-token")}, timeout_seconds=10)
    assert calls[0]["host"] == selected.options["server_hostname"] and "user" not in calls[0]
    assert calls[0]["authenticator"] == "oauth" and calls[0]["token"] == "service-token"
    assert snowflake.connector.ConnectionConfig(**calls[0]).paramstyle == "qmark"


def test_native_connection_records_native_mode_with_bounded_pandas_materialization(
    tmp_path, monkeypatch
):
    import json

    from gmldf.data_io.snowflake import read_table

    selected = native_connection()
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", selected.options["account"])
    monkeypatch.setenv("SNOWFLAKE_HOST", selected.options["server_hostname"])
    calls = []

    def secret(ref):
        calls.append(ref)
        return "token"

    result = read_table(
        lambda *args, **kwargs: Client([]),
        selected,
        source(),
        context(tmp_path, credential_resolver=secret),
    )
    assert calls == ["service_token"] and result.engine == "pandas" and result.row_count == 0
    assert json.loads(result.source_version)["mode"] == "native"


def test_native_mode_rejects_outside_platform_context_before_token_resolution(
    tmp_path, monkeypatch
):
    from gmldf.data_io.snowflake import read_table

    monkeypatch.delenv("SNOWFLAKE_HOST", raising=False)
    monkeypatch.delenv("SNOWFLAKE_ACCOUNT", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("wrong host reached token/client")

    with pytest.raises(FrameworkError) as error:
        read_table(
            forbidden,
            native_connection(),
            source(),
            context(tmp_path, credential_resolver=forbidden),
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
