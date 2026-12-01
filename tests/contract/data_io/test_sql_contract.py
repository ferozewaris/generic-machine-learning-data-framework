"""Real SQLite transactions test shared semantics, not enterprise-driver support."""

import sqlite3

import pytest

from gmldf.core.config import ConfigError, OutputSpec
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.sql import WriteIdentity, publish_transaction, quote_identifier, select_equal


@pytest.mark.parametrize(
    "driver,expected",
    [
        ("sqlserver", "[dbo].[items]"),
        ("oracle", '"dbo"."items"'),
        ("snowflake", '"dbo"."items"'),
        ("databricks", "`dbo`.`items`"),
    ],
)
def test_only_validated_identifier_segments_are_quoted(driver, expected):
    assert quote_identifier("dbo.items", driver) == expected
    for invalid in ["items; DROP TABLE x", "a..b", "a]b", 'a"b', "a`b", "a b", "", "a.*"]:
        with pytest.raises(ConfigError):
            quote_identifier(invalid, driver)


def test_sql_values_are_bound_never_interpolated():
    hostile = "λ'; DELETE FROM items; --"
    statement, values = select_equal(
        "dbo.items", ["name"], {"name": hostile, "count": 3}, "sqlserver"
    )
    assert statement == "SELECT [name] FROM [dbo].[items] WHERE [name] = ? AND [count] = ?"
    assert values == (hostile, 3) and hostile not in statement
    statement, values = select_equal("items", ["name"], {"name": hostile}, "oracle")
    assert statement == 'SELECT "name" FROM "items" WHERE "name" = :1'
    assert values == (hostile,)


class Transaction:
    """Adapter obligation: atomic unique ledger reservation in the same transaction."""

    def __init__(self, connection, *, lose_ack=False):
        self.connection, self.lose_ack = connection, lose_ack

    def begin(self):
        self.connection.execute("BEGIN IMMEDIATE")

    def claim(self, key, fingerprint):
        row = self.connection.execute(
            "SELECT fingerprint, count FROM ledger WHERE key=?", (key,)
        ).fetchone()
        if row is not None:
            if row[0] != fingerprint:
                raise ConfigError("write_key", "changed_payload_or_config")
            return row[1]
        self.connection.execute("INSERT INTO ledger VALUES (?, ?, NULL)", (key, fingerprint))
        return None

    def finish(self, key, count):
        self.connection.execute("UPDATE ledger SET count=? WHERE key=?", (count, key))

    def commit(self):
        self.connection.commit()
        if self.lose_ack:
            raise ConnectionError("secret driver endpoint")

    def rollback(self):
        self.connection.rollback()


@pytest.fixture
def database(tmp_path):
    connection = sqlite3.connect(tmp_path / "database.sqlite")
    connection.execute("CREATE TABLE items (value TEXT)")
    connection.execute(
        "CREATE TABLE ledger (key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, count INTEGER)"
    )
    connection.commit()
    yield connection
    connection.close()


def identity(**changes):
    return WriteIdentity.model_validate(
        {
            "key": "run_output",
            "payload_checksum": "sha256:" + "a" * 64,
            "config_digest": "sha256:" + "b" * 64,
            **changes,
        }
    )


def sink():
    return OutputSpec(id="out", dataset="raw", connector="sqlserver", table="items", mode="append")


def write_rows(transaction):
    transaction.connection.execute("INSERT INTO items VALUES (?)", ("λ",))
    return 1


def test_real_transaction_commits_rows_and_durable_deduplication(database):
    tx = Transaction(database)
    first = publish_transaction(tx, sink(), "sqlserver://warehouse/items", identity(), write_rows)
    second = publish_transaction(tx, sink(), "sqlserver://warehouse/items", identity(), write_rows)
    assert first.commit_status == second.commit_status == "committed"
    assert first.row_count == second.row_count == 1
    assert database.execute("SELECT value FROM items").fetchall() == [("λ",)]
    with pytest.raises(WriteFailure) as changed:
        publish_transaction(
            tx,
            sink(),
            "sqlserver://warehouse/items",
            identity(payload_checksum="sha256:" + "c" * 64),
            write_rows,
        )
    assert changed.value.receipt.commit_status == "not_committed"
    assert database.execute("SELECT count(*) FROM items").fetchone()[0] == 1


def test_real_rollback_removes_business_rows_and_ledger(database):
    def failing(tx):
        write_rows(tx)
        raise ValueError("secret")

    with pytest.raises(WriteFailure) as failure:
        publish_transaction(
            Transaction(database), sink(), "sqlserver://warehouse/items", identity(), failing
        )
    assert failure.value.receipt.commit_status == "not_committed"
    assert database.execute("SELECT count(*) FROM items").fetchone()[0] == 0
    assert database.execute("SELECT count(*) FROM ledger").fetchone()[0] == 0


def test_lost_commit_ack_is_unknown_then_reconciled_without_repeated_append(database):
    with pytest.raises(WriteFailure) as failure:
        publish_transaction(
            Transaction(database, lose_ack=True),
            sink(),
            "sqlserver://warehouse/items",
            identity(),
            write_rows,
        )
    assert failure.value.receipt.commit_status == "unknown"
    assert failure.value.receipt.retry_safety == "never"
    receipt = publish_transaction(
        Transaction(database), sink(), "sqlserver://warehouse/items", identity(), write_rows
    )
    assert receipt.commit_status == "committed" and receipt.row_count == 1
    assert database.execute("SELECT count(*) FROM items").fetchone()[0] == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), ["nested"], {"unsafe": "value"}])
def test_non_scalar_or_nonfinite_parameters_are_rejected(value):
    with pytest.raises(ConfigError):
        select_equal("items", ["value"], {"value": value}, "sqlserver")


def test_null_predicate_preserves_sql_null_semantics():
    assert select_equal("items", ["value"], {"value": None}, "oracle") == (
        'SELECT "value" FROM "items" WHERE "value" IS NULL',
        (),
    )


def test_read_bounds_and_explicit_snapshot_limitations(database):
    from gmldf.data_io.sql import ReadBounds, fetch_bounded

    database.executemany("INSERT INTO items VALUES (?)", [("λ",), (None,), ("long",)])
    rows, snapshot = fetch_bounded(
        database.execute("SELECT value FROM items"),
        ReadBounds(max_rows=3, max_bytes=100, consistency="limited"),
    )
    assert rows == [("λ",), (None,), ("long",)]
    assert snapshot.version is None and snapshot.consistency == "limited"
    assert snapshot.row_count == 3
    for limits in [{"max_rows": 2, "max_bytes": 100}, {"max_rows": 10, "max_bytes": 1}]:
        from gmldf.core.errors import FrameworkError

        with pytest.raises(FrameworkError) as error:
            fetch_bounded(
                database.execute("SELECT value FROM items"),
                ReadBounds(**limits, consistency="limited"),
            )
        assert error.value.error.code == "RESOURCE_LIMIT"
    with pytest.raises(ConfigError):
        fetch_bounded(
            database.execute("SELECT value FROM items"),
            ReadBounds(max_rows=10, max_bytes=100, consistency="repeatable"),
        )


def test_read_preserves_native_decimal_timestamp_and_unicode_values():
    from datetime import datetime, timezone
    from decimal import Decimal

    from gmldf.data_io.sql import ReadBounds, fetch_bounded

    row = (Decimal("123.450"), datetime(2026, 1, 1, tzinfo=timezone.utc), "λ", b"bytes")

    class Cursor:
        remaining = [row]

        def fetchmany(self, count):
            selected, self.remaining = self.remaining[:count], self.remaining[count:]
            return selected

    rows, snapshot = fetch_bounded(
        Cursor(),
        ReadBounds(max_rows=1, max_bytes=1000, consistency="repeatable"),
        version="snapshot-123",
    )
    assert rows == [row] and snapshot.version == "snapshot-123"


@pytest.mark.parametrize("code", ["RESOURCE_LIMIT", "DATA_INVALID", "AUTH_FAILED"])
def test_typed_failures_retain_safe_code_after_real_transaction_rollback(database, code):
    from gmldf.core.errors import FrameworkError

    def failing(tx):
        write_rows(tx)
        raise FrameworkError(code, path="sql.operation")

    with pytest.raises(WriteFailure) as failure:
        publish_transaction(
            Transaction(database), sink(), "sqlserver://warehouse/items", identity(), failing
        )
    assert failure.value.error.code == code
    assert failure.value.receipt.commit_status == "not_committed"
    assert database.execute("SELECT count(*) FROM items").fetchone()[0] == 0


def test_durable_write_identifier_survives_receipt_serialization_and_reconciliation(database):
    from gmldf.core.types import WriteReceipt

    first = publish_transaction(
        Transaction(database), sink(), "sqlserver://warehouse/items", identity(), write_rows
    )
    restored = WriteReceipt.model_validate_json(first.model_dump_json())
    assert restored.commit_id is not None and restored.commit_id.startswith("sha256:")
    again = publish_transaction(
        Transaction(database), sink(), "sqlserver://warehouse/items", identity(), write_rows
    )
    assert restored.commit_id == again.commit_id


def test_sql_row_preparation_preserves_native_string_nulls_but_rejects_numeric_nan(tmp_path):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.errors import FrameworkError
    from gmldf.core.types import ColumnSpec, DatasetRef
    from gmldf.data_io.sql import ReadBounds, prepare_rows

    frame = pd.DataFrame(
        {"LABEL": pd.Series(["λ", None], dtype=pd.StringDtype(na_value=float("nan")))}
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        columns=[ColumnSpec(name="LABEL", dtype="string")],
    ).with_handle(frame)
    bounds = ReadBounds(max_rows=10, max_bytes=10000, consistency="limited")
    assert prepare_rows(dataset, bounds, context(tmp_path))[0] == [("λ",), (None,)]
    numeric = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        columns=[ColumnSpec(name="VALUE", dtype="float64")],
    ).with_handle(pd.DataFrame({"VALUE": [float("nan")]}))
    with pytest.raises(FrameworkError):
        prepare_rows(numeric, bounds, context(tmp_path))
