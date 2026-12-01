"""Atomic create-only Snowflake CTAS contracts; no real warehouse certification."""

from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest
from test_object_store import context
from test_snowflake_read import connection

from gmldf.core.config import OutputSpec
from gmldf.core.types import ColumnSpec, DatasetRef, WriteReceipt
from gmldf.data_io.base import WriteFailure


def example(tmp_path, **changes):
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=2,
        columns=[
            ColumnSpec(name="ID", dtype="int64", nullable=False),
            ColumnSpec(name="AMOUNT", dtype="decimal"),
            ColumnSpec(name="LABEL", dtype="string"),
        ],
        source_version="input:3",
    ).with_handle(
        pd.DataFrame(
            {
                "ID": pd.Series([1, 2], dtype="Int64"),
                "AMOUNT": [Decimal("123.45"), None],
                "LABEL": ["λ';DROP TABLE x;--", None],
            }
        )
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="snowflake",
        connection="sf",
        table="DB.PUBLIC.RESULTS",
        options={
            "max_rows": 10,
            "max_bytes": 10000,
            "decimals": {"AMOUNT": {"precision": 10, "scale": 2}},
        },
        **changes,
    )
    return dataset, sink, context(tmp_path, credential_resolver=lambda ref: "secret")


class Client:
    def __init__(self, *, error=None, close_error=False):
        self.error, self.close_error = error, close_error
        self.calls, self.closed, self.cursor_closed = [], False, False
        self.sfqid = "12345678-1234-5678-1234-567812345678"
        self.stats = SimpleNamespace(num_rows_inserted=2)

    def cursor(self):
        owner = self

        class Cursor:
            sfqid, stats = owner.sfqid, owner.stats

            def execute(self, statement, parameters=(), **kwargs):
                owner.calls.append((statement, parameters, kwargs))
                if owner.error:
                    raise owner.error

            def close(self):
                owner.cursor_closed = True

        return Cursor()

    def close(self):
        self.closed = True
        if self.close_error:
            raise RuntimeError("close failed")


def test_single_atomic_create_uses_bound_values_and_durable_query_receipt(tmp_path):
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path)
    client = Client()
    result = write_table(lambda *args, **kwargs: client, connection(), dataset, sink, ctx)
    sql, params, _ = client.calls[0]
    assert sql.startswith('CREATE TABLE "DB"."PUBLIC"."RESULTS"') and "OR REPLACE" not in sql
    assert "DROP" not in sql and "DROP" in params[2] and params[1] == Decimal("123.45")
    assert "NUMBER(10,2)" in sql and sql.count("?") == 6
    persisted = WriteReceipt.model_validate_json(result.model_dump_json())
    assert persisted.commit_status == "committed" and persisted.commit_id == client.sfqid
    assert persisted.row_count == 2 and persisted.source_version == "input:3"
    assert client.closed and client.cursor_closed and len(client.calls) == 1


@pytest.mark.parametrize("close_error,expected", [(False, "unknown"), (True, "committed")])
def test_lost_ack_and_postcommit_cleanup_keep_truthful_receipts(tmp_path, close_error, expected):
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path)
    client = Client(
        error=None if close_error else RuntimeError("lost ack"), close_error=close_error
    )
    with pytest.raises(WriteFailure) as error:
        write_table(lambda *args, **kwargs: client, connection(), dataset, sink, ctx)
    assert error.value.receipt.commit_status == expected
    assert error.value.receipt.retry_safety == "never" and client.closed


@pytest.mark.parametrize("mode", ["append", "overwrite", "upsert"])
def test_unsupported_mutating_modes_reject_before_identity(tmp_path, mode):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path, mode=mode)
    with pytest.raises(FrameworkError):
        write_table(
            lambda *args, **kwargs: pytest.fail("opened client"), connection(), dataset, sink, ctx
        )


def test_decimal_precision_loss_rejects_before_identity(tmp_path):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path)
    dataset.handle.loc[0, "AMOUNT"] = Decimal("1.234")
    with pytest.raises(FrameworkError):
        write_table(
            lambda *args, **kwargs: pytest.fail("opened client"), connection(), dataset, sink, ctx
        )


def test_empty_create_uses_typed_zero_row_select(tmp_path):
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path)
    dataset = dataset.model_copy(update={"row_count": 0}).with_handle(dataset.handle.iloc[:0])
    client = Client()
    client.stats.num_rows_inserted = 0
    result = write_table(lambda *args, **kwargs: client, connection(), dataset, sink, ctx)
    assert result.row_count == 0 and client.calls[0][0].endswith("WHERE FALSE")
    assert client.calls[0][1] == () and "NOT NULL" in client.calls[0][0]


def test_writer_is_selected_and_rejects_planned_profile_before_identity(tmp_path):
    from types import SimpleNamespace

    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.snowflake_write import SnowflakeWriter
    from gmldf.execution.local import _data_providers

    _, sink, ctx = example(tmp_path)
    config = SimpleNamespace(
        engine="pandas", kind="data", connections={"sf": connection()}, sources=[], outputs=[sink]
    )
    writer = _data_providers(config).writers["snowflake"]
    assert isinstance(writer, SnowflakeWriter) and writer.capabilities[0].status == "planned"
    with pytest.raises(FrameworkError) as error:
        writer.validate(sink, ctx)
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_service_write_rejects_wrong_host_before_token_or_statement(tmp_path, monkeypatch):
    from test_snowflake_read import native_connection

    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.snowflake_write import write_table

    dataset, sink, ctx = example(tmp_path)
    monkeypatch.delenv("SNOWFLAKE_HOST", raising=False)
    monkeypatch.delenv("SNOWFLAKE_ACCOUNT", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("wrong native host reached client")

    with pytest.raises(FrameworkError) as error:
        write_table(forbidden, native_connection(), dataset, sink, ctx)
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
