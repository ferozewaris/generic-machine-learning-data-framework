"""SQL Server transaction statement contracts; live database evidence is separate."""

import pytest

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.data_io.sqlserver import SQLServerTransaction


class Cursor:
    def __init__(self, selected=None):
        self.selected, self.calls = selected, []

    def execute(self, statement, values=()):
        self.calls.append((statement, values))
        return self

    def fetchone(self):
        return self.selected


class Database:
    def __init__(self):
        self.committed = self.rolled_back = False

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def test_sqlserver_ledger_reservation_is_serialized_and_values_bound():
    cursor, database = Cursor(), Database()
    tx = SQLServerTransaction(database, cursor, "audit.gmldf_writes")
    tx.begin()
    assert tx.claim("run:output", "sha256:" + "a" * 64) is None
    tx.finish("run:output", 2)
    tx.commit()
    assert database.committed
    assert "SERIALIZABLE" in cursor.calls[0][0] and "XACT_ABORT ON" in cursor.calls[0][0]
    select, parameters = cursor.calls[1]
    assert "WITH (UPDLOCK, HOLDLOCK)" in select and parameters == ("run:output",)
    assert "[audit].[gmldf_writes]" in select and "run:output" not in select
    assert cursor.calls[2][1] == ("run:output", "sha256:" + "a" * 64)
    assert cursor.calls[3][1] == (2, "run:output")


def test_exact_replay_returns_committed_count_but_changed_or_pending_identity_rejects():
    cursor, database = Cursor(("sha256:" + "a" * 64, 2)), Database()
    tx = SQLServerTransaction(database, cursor, "audit.gmldf_writes")
    assert tx.claim("run:output", "sha256:" + "a" * 64) == 2
    with pytest.raises(ConfigError):
        tx.claim("run:output", "sha256:" + "b" * 64)
    cursor.selected = ("sha256:" + "a" * 64, None)
    with pytest.raises(ConfigError):
        tx.claim("run:output", "sha256:" + "a" * 64)
    tx.rollback()
    assert database.rolled_back


def test_ledger_identifier_cannot_select_another_database_or_execute_sql():
    for ledger in ["db.schema.table", "schema.table;DROP TABLE x", "table"]:
        with pytest.raises(ConfigError):
            SQLServerTransaction(Database(), Cursor(), ledger)


def test_new_table_write_is_nonreplacement_and_bound(tmp_path):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.config import ConnectionSpec, OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.sqlserver_write import write_table

    cursor, database = Cursor(), Database()
    cursor.close = lambda: None
    cursor.executemany = lambda sql, values: cursor.calls.append((sql, values))
    database.cursor = lambda: cursor
    database.close = lambda: None
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=2,
        columns=[ColumnSpec(name="value", dtype="int64")],
    ).with_handle(pd.DataFrame({"value": pd.Series([1, None], dtype="Int64")}))
    connection = ConnectionSpec(
        options={"server": "db.example.test", "database": "isolated"},
        credential_refs={"username": "user", "password": "password"},
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="sqlserver",
        connection="db",
        table="results.items",
        options={"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
    )
    receipt = write_table(
        lambda *args, **kwargs: database,
        connection,
        dataset,
        sink,
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert receipt.commit_status == "committed" and receipt.row_count == 2 and database.committed
    statements = [sql for sql, values in cursor.calls]
    assert "CREATE TABLE [results].[items] ([value] BIGINT NULL)" in statements
    assert all("DROP" not in sql and "DELETE" not in sql for sql in statements)
    business = [
        (sql, values) for sql, values in cursor.calls if "INSERT INTO [results].[items]" in sql
    ]
    assert business == [("INSERT INTO [results].[items] ([value]) VALUES (?)", [(1,), (None,)])]


def test_unsafe_write_modes_and_ledger_destination_collision_reject_offline():
    from gmldf.core.config import OutputSpec
    from gmldf.data_io.sqlserver_write import validate_sink

    for values in [
        {"mode": "append"},
        {"mode": "overwrite"},
        {"mode": "upsert"},
        {"table": "audit.gmldf_writes"},
    ]:
        sink = OutputSpec.model_validate(
            {
                "id": "out",
                "dataset": "raw",
                "connector": "sqlserver",
                "table": "results.items",
                "options": {"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
                **values,
            }
        )
        with pytest.raises((ConfigError, FrameworkError)):
            validate_sink(sink)


def test_writable_connection_is_explicit_and_scoped(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gmldf.core.secrets import Secret
    from gmldf.data_io.sqlserver import connect_sqlserver

    calls = []
    native = SimpleNamespace(timeout=0)

    def connect(text, **kwargs):
        calls.append(kwargs)
        return native

    monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(connect=connect))
    connect_sqlserver(
        {"server": "db.example.test", "database": "isolated"},
        {"username": Secret("user"), "password": Secret("secret")},
        timeout_seconds=2,
        readonly=False,
    )
    assert calls[0]["readonly"] is False and calls[0]["autocommit"] is False


def test_native_frame_rejects_unknown_declared_types():
    from gmldf.data_io.sqlserver import native_frame

    with pytest.raises(FrameworkError) as failure:
        native_frame([(1,)], {"x": "unsupported"})
    assert failure.value.error.code == "DATA_INVALID"


def test_writer_rejects_timestamp_precision_loss_before_connection(tmp_path):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.config import ConnectionSpec, OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.sqlserver_write import write_table

    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=1,
        columns=[ColumnSpec(name="instant", dtype="timestamp")],
    ).with_handle(pd.DataFrame({"instant": [pd.Timestamp("2026-01-01T00:00:00.000000001")]}))
    connection = ConnectionSpec(
        options={"server": "db.example.test", "database": "isolated"},
        credential_refs={"username": "user", "password": "password"},
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="sqlserver",
        table="results.items",
        options={"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
    )

    def forbidden(*args, **kwargs):
        pytest.fail("invalid timestamp reached identity or driver")

    with pytest.raises(FrameworkError) as failure:
        write_table(
            forbidden, connection, dataset, sink, context(tmp_path, credential_resolver=forbidden)
        )
    assert failure.value.error.code == "DATA_INVALID"


def test_public_writer_is_planned_and_cannot_resolve_identity(tmp_path):
    from test_object_store import context

    from gmldf.core.config import validate_config
    from gmldf.data_io.sqlserver_write import SQLServerWriter
    from gmldf.execution.local import _providers

    config = validate_config(
        {
            "schema_version": 1,
            "name": "sqlwrite",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {
                "db": {
                    "options": {"server": "db.example.test", "database": "isolated"},
                    "credential_refs": {"username": "user", "password": "password"},
                }
            },
            "sources": [
                {
                    "id": "raw",
                    "connector": "csv",
                    "location": "input.csv",
                    "columns": {"x": "int64"},
                    "options": {"encoding": "utf-8", "delimiter": ",", "null_values": ["NULL"]},
                }
            ],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "raw",
                    "connector": "sqlserver",
                    "connection": "db",
                    "table": "results.items",
                    "options": {"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
                }
            ],
        }
    )
    writer = _providers(config).writers["sqlserver"]
    assert isinstance(writer, SQLServerWriter) and all(
        cap.status == "planned" for cap in writer.capabilities
    )
    with pytest.raises(FrameworkError) as error:
        writer.validate(config.outputs[0], context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


@pytest.mark.parametrize(
    "stage,status", [("create", "not_committed"), ("commit", "unknown"), ("cleanup", "committed")]
)
def test_failure_receipts_survive_commit_uncertainty_and_cleanup(tmp_path, stage, status):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.config import ConnectionSpec, OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.base import WriteFailure
    from gmldf.data_io.sqlserver_write import write_table

    cursor, database = Cursor(), Database()
    state = {"cursor_closed": False, "database_closed": False}

    def fail():
        raise RuntimeError("secret endpoint")

    original_execute = cursor.execute

    def execute(sql, values=()):
        if stage == "create" and sql.startswith("CREATE TABLE"):
            fail()
        return original_execute(sql, values)

    cursor.execute = execute
    cursor.executemany = lambda sql, values: cursor.calls.append((sql, values))
    cursor.close = lambda: state.update(cursor_closed=True)
    database.cursor = lambda: cursor

    def close():
        state["database_closed"] = True
        if stage == "cleanup":
            fail()

    database.close = close
    if stage == "commit":
        database.commit = fail
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=1,
        source_version="source-v1",
        columns=[ColumnSpec(name="value", dtype="int64")],
    ).with_handle(pd.DataFrame({"value": pd.Series([1], dtype="Int64")}))
    connection = ConnectionSpec(
        options={"server": "db.example.test", "database": "isolated"},
        credential_refs={"username": "user", "password": "password"},
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="sqlserver",
        table="results.items",
        options={"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
    )
    with pytest.raises(WriteFailure) as error:
        write_table(
            lambda *args, **kwargs: database,
            connection,
            dataset,
            sink,
            context(tmp_path, credential_resolver=lambda ref: "secret"),
        )
    receipt = error.value.receipt
    assert receipt.commit_status == status and receipt.retry_safety == "never"
    assert receipt.source_version == "source-v1"
    assert all(state.values()) and "secret" not in str(error.value)
    if stage == "cleanup":
        assert receipt.row_count == 1 and receipt.commit_id.startswith("sha256:")
    else:
        assert database.rolled_back


def test_nonnullable_dataset_schema_is_enforced_before_connection(tmp_path):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.config import ConnectionSpec, OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.sqlserver_write import write_table

    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=1,
        columns=[ColumnSpec(name="value", dtype="int64", nullable=False)],
    ).with_handle(pd.DataFrame({"value": pd.Series([None], dtype="Int64")}))
    connection = ConnectionSpec(
        options={"server": "db.example.test", "database": "isolated"},
        credential_refs={"username": "user", "password": "password"},
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="sqlserver",
        table="results.items",
        options={"ledger": "audit.gmldf_writes", "max_rows": 10, "max_bytes": 1000},
    )

    def forbidden(*args, **kwargs):
        pytest.fail("nonnullable schema violation reached identity or driver")

    with pytest.raises(FrameworkError) as failure:
        write_table(
            forbidden, connection, dataset, sink, context(tmp_path, credential_resolver=forbidden)
        )
    assert failure.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize(
    "value,precision,scale,accepted",
    [
        ("123.45", 5, 2, True),
        ("-123.45", 5, 2, True),
        ("123.456", 5, 2, False),
        ("1000", 5, 2, False),
        ("99999999999999999999999999999999999999", 38, 0, True),
        ("0.1", 1, 1, True),
        ("1", 1, 1, False),
    ],
)
def test_decimal_publication_preserves_exact_precision_and_declared_schema(
    tmp_path, value, precision, scale, accepted
):
    from decimal import Decimal

    import pandas as pd
    from test_object_store import context

    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.sqlserver_write import WriteOptions, _prepare

    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=1,
        columns=[ColumnSpec(name="value", dtype="decimal", nullable=False)],
    ).with_handle(pd.DataFrame({"value": [Decimal(value)]}))
    options = WriteOptions(
        ledger="audit.gmldf_writes",
        max_rows=10,
        max_bytes=10000,
        decimals={"value": {"precision": precision, "scale": scale}},
    )
    if accepted:
        rows, _, definitions, checksum = _prepare(dataset, options, context(tmp_path))
        assert rows == [(Decimal(value),)]
        assert definitions == [f"[value] DECIMAL({precision},{scale}) NOT NULL"]
        assert checksum.startswith("sha256:")
    else:
        with pytest.raises(FrameworkError) as error:
            _prepare(dataset, options, context(tmp_path))
        assert error.value.error.code == "DATA_INVALID"
