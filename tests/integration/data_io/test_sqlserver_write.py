"""Opt-in new result tables under an explicitly approved existing schema/ledger."""

import os
from functools import partial
from uuid import uuid4

import pandas as pd
import pytest

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.sql import quote_identifier
from gmldf.data_io.sqlserver import connect_sqlserver, read_table
from gmldf.data_io.sqlserver_write import validate_sink, write_table

pytestmark = pytest.mark.integration


def test_real_commit_ack_reconciliation_preserves_existing_table(tmp_path):
    if os.environ.get("GMLDF_TEST_SQLSERVER_WRITE_APPROVED") != "1":
        pytest.fail(
            "explicit approval for isolated SQL Server result table creation/cleanup is required"
        )
    required = [
        "GMLDF_TEST_SQLSERVER_HOST",
        "GMLDF_TEST_SQLSERVER_DATABASE",
        "GMLDF_TEST_SQLSERVER_USERNAME",
        "GMLDF_TEST_SQLSERVER_PASSWORD",
        "GMLDF_TEST_SQLSERVER_RESULT_SCHEMA",
        "GMLDF_TEST_SQLSERVER_LEDGER",
    ]
    if any(not os.environ.get(name) for name in required):
        pytest.fail("approved SQL Server write settings/identity/schema/ledger are required")
    schema = os.environ["GMLDF_TEST_SQLSERVER_RESULT_SCHEMA"]
    if "." in schema:
        pytest.fail("one explicitly approved result schema is required")
    quote_identifier(schema, "sqlserver")
    suffix = uuid4().hex
    table = schema + ".gmldf_" + suffix
    connection = ConnectionSpec(
        options={"server": os.environ[required[0]], "database": os.environ[required[1]]},
        credential_refs={"username": required[2], "password": required[3]},
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="write_" + suffix,
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="sqlserver",
        table=table,
        options={
            "ledger": os.environ[required[5]],
            "max_rows": 10,
            "max_bytes": 10000,
            "timeout_seconds": 10,
        },
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=2,
        columns=[ColumnSpec(name="value", dtype="int64")],
    ).with_handle(pd.DataFrame({"value": pd.Series([1, None], dtype="Int64")}))
    validate_sink(sink)
    factory = partial(connect_sqlserver, readonly=False)

    class LostAck:
        def __init__(self, native):
            self.native = native

        def cursor(self):
            return self.native.cursor()

        def commit(self):
            self.native.commit()
            raise ConnectionError("injected lost acknowledgement after real commit")

        def rollback(self):
            self.native.rollback()

        def close(self):
            self.native.close()

    try:
        with pytest.raises(WriteFailure) as ambiguous:
            write_table(
                lambda *args, **kwargs: LostAck(factory(*args, **kwargs)),
                connection,
                dataset,
                sink,
                context,
            )
        assert ambiguous.value.receipt.commit_status == "unknown"
        reconciled = write_table(factory, connection, dataset, sink, context)
        assert reconciled.commit_status == "committed" and reconciled.row_count == 2
        changed = dataset.with_handle(pd.DataFrame({"value": pd.Series([99, None], dtype="Int64")}))
        with pytest.raises(WriteFailure) as reused:
            write_table(factory, connection, changed, sink, context)
        assert reused.value.receipt.commit_status == "not_committed"
        source = SourceSpec(
            id="verified",
            connector="sqlserver",
            table=table,
            columns={"value": "int64"},
            options={
                "max_rows": 2,
                "max_bytes": 1000,
                "consistency": "limited",
                "timeout_seconds": 10,
            },
        )
        actual = read_table(connect_sqlserver, connection, source, context)
        assert actual.row_count == 2 and actual.handle["value"].dropna().tolist() == [1]
        assert actual.handle["value"].isna().sum() == 1
    finally:
        # Exact UUID table/key only; no listing, schema migration or shared-ledger cleanup.
        from gmldf.core.secrets import Credentials

        native = factory(
            connection.options,
            Credentials(connection, os.environ.__getitem__).resolve(),
            timeout_seconds=10,
        )
        try:
            cursor = native.cursor()
            try:
                cursor.execute(f"DROP TABLE IF EXISTS {quote_identifier(table, 'sqlserver')}")
                cursor.execute(
                    f"DELETE FROM {quote_identifier(sink.options['ledger'], 'sqlserver')} WHERE [write_key] = ?",
                    (context.identity.run_id + ":out",),
                )
                native.commit()
            finally:
                cursor.close()
        finally:
            native.close()
