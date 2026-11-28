"""Oracle DML/ledger contracts with fake cursors; no live account certification."""

from decimal import Decimal

import pytest

from gmldf.core.config import ConfigError
from gmldf.data_io.oracle_write import OracleTransaction


class Cursor:
    def __init__(self, selected=None):
        self.selected, self.calls, self.rowcount = selected, [], 1

    def execute(self, sql, parameters=(), **options):
        self.calls.append((sql, parameters, options))

    def fetchone(self):
        return self.selected


class Database:
    def __init__(self):
        self.committed = self.rolled_back = False

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def test_reservation_and_business_write_share_an_implicit_serializable_transaction():
    cursor, native = Cursor(), Database()
    tx = OracleTransaction(native, cursor, "AUDIT.GMLDF_WRITES")
    tx.begin()
    assert cursor.calls[0][0] == "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE"
    assert tx.claim("run:out", "sha256:" + "a" * 64) is None
    sql, parameters, _ = cursor.calls[1]
    assert "FOR UPDATE" in sql and parameters == ("run:out",)
    assert "run:out" not in sql and '"AUDIT"."GMLDF_WRITES"' in sql
    assert cursor.calls[2][1] == ("run:out", "sha256:" + "a" * 64)
    tx.finish("run:out", 2)
    assert cursor.calls[-1][1] == (2, "run:out")
    tx.commit()
    assert native.committed


def test_exact_replay_reconciles_but_changed_pending_and_oversized_counts_reject():
    cursor, native = Cursor(("sha256:" + "a" * 64, Decimal("2"))), Database()
    tx = OracleTransaction(native, cursor, "AUDIT.GMLDF_WRITES")
    assert tx.claim("run:out", "sha256:" + "a" * 64) == 2
    for row in [
        ("sha256:" + "b" * 64, 2),
        ("sha256:" + "a" * 64, None),
        ("sha256:" + "a" * 64, Decimal("1e1000000")),
    ]:
        cursor.selected = row
        with pytest.raises(ConfigError):
            tx.claim("run:out", "sha256:" + "a" * 64)
    tx.rollback()
    assert native.rolled_back


def test_lost_ledger_reservation_cannot_be_finalized():
    cursor = Cursor()
    cursor.rowcount = 0
    tx = OracleTransaction(Database(), cursor, "AUDIT.GMLDF_WRITES")
    with pytest.raises(ConfigError):
        tx.finish("run:out", 1)


class BusinessCursor(Cursor):
    def __init__(self, metadata):
        super().__init__()
        self.metadata, self.inserted, self.closed, self.bind_types = metadata, [], False, None

    def fetchmany(self, count):
        return self.metadata[:count]

    def setinputsizes(self, *types):
        self.bind_types = types

    def executemany(self, sql, rows):
        self.calls.append((sql, rows, {}))
        self.inserted.extend(rows)

    def close(self):
        self.closed = True


def example(tmp_path, frame=None):
    import pandas as pd
    from test_object_store import context

    from gmldf.core.config import ConnectionSpec, OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef

    frame = (
        pd.DataFrame(
            {
                "ID": pd.Series([1, 2], dtype="Int64"),
                "AMOUNT": [Decimal("1.25"), None],
                "LABEL": pd.Series(["λ", "two"], dtype="string"),
            }
        )
        if frame is None
        else frame
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=len(frame),
        columns=[
            ColumnSpec(name="ID", dtype="int64", nullable=False),
            ColumnSpec(name="AMOUNT", dtype="decimal"),
            ColumnSpec(name="LABEL", dtype="string"),
        ],
    ).with_handle(frame)
    connection = ConnectionSpec(
        options={"host": "db.example.test", "service_name": "testpdb"},
        credential_refs={"username": "user", "password": "password"},
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="oracle",
        table="RESULTS.ITEMS",
        mode="append",
        options={"ledger": "AUDIT.GMLDF_WRITES", "max_rows": 10, "max_bytes": 10000},
    )
    return dataset, connection, sink, context(tmp_path, credential_resolver=lambda ref: "secret")


def metadata():
    return [
        ("ID", "NUMBER", Decimal(19), Decimal(0), "N", None, "NO", "NO"),
        ("AMOUNT", "NUMBER", Decimal(5), Decimal(2), "Y", None, "NO", "NO"),
        ("LABEL", "NVARCHAR2", None, None, "Y", Decimal(100), "NO", "NO"),
    ]


def test_append_is_bound_to_existing_exact_schema_and_never_uses_ddl(tmp_path):
    import oracledb

    from gmldf.data_io.oracle_write import write_table

    dataset, connection, sink, context = example(tmp_path)
    ledger, business, native = Cursor(), BusinessCursor(metadata()), Database()
    state = {"ledger_closed": False, "database_closed": False}
    ledger.close = lambda: state.update(ledger_closed=True)
    cursors = iter([ledger, business])
    native.cursor = lambda: next(cursors)
    native.close = lambda: state.update(database_closed=True)
    receipt = write_table(lambda *args, **kwargs: native, connection, dataset, sink, context)
    assert receipt.commit_status == "committed" and receipt.row_count == 2
    assert native.committed and business.closed and all(state.values())
    assert business.inserted == [(1, Decimal("1.25"), "λ"), (2, None, "two")]
    assert business.bind_types == (
        oracledb.DB_TYPE_NUMBER,
        oracledb.DB_TYPE_NUMBER,
        oracledb.DB_TYPE_NVARCHAR,
    )
    sql, values, _ = business.calls[-1]
    assert sql == 'INSERT INTO "RESULTS"."ITEMS" ("ID", "AMOUNT", "LABEL") VALUES (:1, :2, :3)'
    assert all(
        not any(keyword in sql for keyword in ("CREATE", "DROP", "TRUNCATE", "DELETE"))
        for sql, _, _ in [*ledger.calls, *business.calls]
    )


def test_rounding_schema_mismatch_rolls_back_ledger_before_any_insert(tmp_path):
    from gmldf.data_io.base import WriteFailure
    from gmldf.data_io.oracle_write import write_table

    dataset, connection, sink, context = example(tmp_path)
    rows = metadata()
    rows[1] = ("AMOUNT", "NUMBER", Decimal(3), Decimal(1), "Y", None, "NO", "NO")
    ledger, business, native = Cursor(), BusinessCursor(rows), Database()
    ledger.close = lambda: None
    cursors = iter([ledger, business])
    native.cursor = lambda: next(cursors)
    native.close = lambda: None
    with pytest.raises(WriteFailure) as error:
        write_table(lambda *args, **kwargs: native, connection, dataset, sink, context)
    assert error.value.receipt.commit_status == "not_committed"
    assert error.value.error.code == "DATA_INVALID"
    assert native.rolled_back and not native.committed and not business.inserted


def test_oracle_empty_string_cannot_silently_become_null(tmp_path):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.oracle_write import write_table

    dataset, connection, sink, context = example(tmp_path)
    frame = dataset.handle.copy()
    frame.loc[0, "LABEL"] = ""

    def forbidden(*args, **kwargs):
        pytest.fail("empty Oracle string reached identity or server")

    with pytest.raises(FrameworkError) as error:
        write_table(
            forbidden,
            connection,
            dataset.with_handle(frame),
            sink,
            context.model_copy(update={"credential_resolver": forbidden}),
        )
    assert error.value.error.code == "DATA_INVALID"


def test_public_append_provider_remains_planned_and_other_modes_reject(tmp_path):
    from gmldf.core.config import validate_config
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.oracle_write import OracleWriter, validate_sink
    from gmldf.execution.local import _providers

    _, connection, sink, context = example(tmp_path)
    for mode in ["error_if_exists", "overwrite", "upsert"]:
        with pytest.raises(FrameworkError):
            validate_sink(sink.model_copy(update={"mode": mode}))
    config = validate_config(
        {
            "schema_version": 1,
            "name": "oracle_append",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {"db": connection.model_dump()},
            "sources": [
                {
                    "id": "raw",
                    "connector": "csv",
                    "location": "input.csv",
                    "columns": {"ID": "int64"},
                    "options": {"encoding": "utf-8", "delimiter": ",", "null_values": ["NULL"]},
                }
            ],
            "outputs": [sink.model_copy(update={"connection": "db"}).model_dump()],
        }
    )
    writer = _providers(config).writers["oracle"]
    assert isinstance(writer, OracleWriter)
    assert all(cap.status == "planned" for cap in writer.capabilities)
    with pytest.raises(FrameworkError) as failure:
        writer.validate(config.outputs[0], context)
    assert failure.value.error.code == "CAPABILITY_UNSUPPORTED"


@pytest.mark.parametrize("stage,status", [("commit", "unknown"), ("cleanup", "committed")])
def test_commit_uncertainty_and_cleanup_preserve_receipts(tmp_path, stage, status):
    from gmldf.data_io.base import WriteFailure
    from gmldf.data_io.oracle_write import write_table

    dataset, connection, sink, context = example(tmp_path)
    dataset = dataset.model_copy(update={"source_version": "source-v1"})
    ledger, business, native = Cursor(), BusinessCursor(metadata()), Database()
    state = {"ledger_closed": False, "database_closed": False}
    ledger.close = lambda: state.update(ledger_closed=True)
    cursors = iter([ledger, business])
    native.cursor = lambda: next(cursors)

    def fail():
        raise ConnectionError("secret endpoint")

    def close():
        state["database_closed"] = True
        if stage == "cleanup":
            fail()

    native.close = close
    if stage == "commit":
        native.commit = fail
    with pytest.raises(WriteFailure) as error:
        write_table(lambda *args, **kwargs: native, connection, dataset, sink, context)
    receipt = error.value.receipt
    assert receipt.commit_status == status and receipt.retry_safety == "never"
    assert receipt.source_version == "source-v1" and all(state.values()) and business.closed
    assert "secret" not in str(error.value)
    if stage == "cleanup":
        assert receipt.row_count == 2 and receipt.commit_id.startswith("sha256:")
    else:
        assert native.rolled_back


@pytest.mark.parametrize("flag", ["virtual", "default_on_null"])
def test_generated_or_default_on_null_columns_reject_before_business_insert(tmp_path, flag):
    from gmldf.data_io.base import WriteFailure
    from gmldf.data_io.oracle_write import write_table

    dataset, connection, sink, context = example(tmp_path)
    schema = metadata()
    row = list(schema[2])
    row[6 if flag == "virtual" else 7] = "YES"
    schema[2] = tuple(row)
    ledger, business, native = Cursor(), BusinessCursor(schema), Database()
    ledger.close = lambda: None
    cursors = iter([ledger, business])
    native.cursor = lambda: next(cursors)
    native.close = lambda: None
    with pytest.raises(WriteFailure) as error:
        write_table(lambda *args, **kwargs: native, connection, dataset, sink, context)
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert error.value.receipt.commit_status == "not_committed"
    assert native.rolled_back and not business.inserted
