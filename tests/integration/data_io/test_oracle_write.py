"""Opt-in DML-only commit reconciliation on existing isolated Oracle tables."""

import os
from decimal import Decimal
from uuid import uuid4

import pandas as pd
import pytest

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.secrets import Credentials
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.oracle import connect_oracle, read_table
from gmldf.data_io.oracle_write import validate_sink, write_table
from gmldf.data_io.sql import quote_identifier

pytestmark = pytest.mark.integration


def test_real_oracle_append_commit_ack_reconciles_without_duplicate(tmp_path):
    if os.environ.get("GMLDF_TEST_ORACLE_WRITE_APPROVED") != "1":
        pytest.fail(
            "explicit approval for isolated existing Oracle result/ledger tables is required"
        )
    names = {
        key: "GMLDF_TEST_ORACLE_" + key.upper()
        for key in ("host", "service_name", "username", "password", "result_table", "ledger")
    }
    if any(not os.environ.get(name) for name in names.values()):
        pytest.fail("approved Oracle host/service/identity/result table/ledger are required")
    connection = ConnectionSpec(
        options={key: os.environ[names[key]] for key in ("host", "service_name")},
        credential_refs={key: names[key] for key in ("username", "password")},
    )
    suffix = uuid4().hex
    first_id = int(suffix[:12], 16)
    ids = (first_id, first_id + 1)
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
        connector="oracle",
        mode="append",
        table=os.environ[names["result_table"]],
        options={
            "ledger": os.environ[names["ledger"]],
            "max_rows": 2,
            "max_bytes": 10000,
            "timeout_seconds": 10,
        },
    )
    validate_sink(sink)
    columns = [
        ColumnSpec(name="ID", dtype="int64", nullable=False),
        ColumnSpec(name="AMOUNT", dtype="decimal"),
        ColumnSpec(name="LABEL", dtype="string"),
    ]
    dataset = DatasetRef(
        id="raw", engine="pandas", materialization="memory", row_count=2, columns=columns
    ).with_handle(
        pd.DataFrame(
            {
                "ID": pd.Series(ids, dtype="Int64"),
                "AMOUNT": [Decimal("1.25"), None],
                "LABEL": pd.Series(["λ", "two"], dtype="string"),
            }
        )
    )
    source = SourceSpec(
        id="verify",
        connector="oracle",
        table=sink.table,
        columns={column.name: column.dtype for column in columns},
        options={
            "max_rows": 2,
            "max_bytes": 10000,
            "timeout_seconds": 10,
            "consistency": "limited",
        },
    )
    initial = read_table(connect_oracle, connection, source, context)
    assert initial.row_count == 0, "operator must provide an empty isolated result table"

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
                lambda *args, **kwargs: LostAck(connect_oracle(*args, **kwargs)),
                connection,
                dataset,
                sink,
                context,
            )
        assert ambiguous.value.receipt.commit_status == "unknown"
        receipt = write_table(connect_oracle, connection, dataset, sink, context)
        assert receipt.commit_status == "committed" and receipt.row_count == 2
        changed_frame = dataset.handle.copy()
        changed_frame.loc[0, "LABEL"] = "changed"
        with pytest.raises(WriteFailure) as changed:
            write_table(
                connect_oracle, connection, dataset.with_handle(changed_frame), sink, context
            )
        assert changed.value.receipt.commit_status == "not_committed"
        actual = read_table(connect_oracle, connection, source, context)
        assert actual.row_count == 2
        records = sorted(actual.handle.to_dict("records"), key=lambda item: item["ID"])
        assert records == [
            {"ID": ids[0], "AMOUNT": Decimal("1.25"), "LABEL": "λ"},
            {"ID": ids[1], "AMOUNT": None, "LABEL": "two"},
        ]
    finally:
        native = connect_oracle(
            connection.options,
            Credentials(connection, os.environ.__getitem__).resolve(),
            timeout_seconds=10,
        )
        try:
            cursor = native.cursor()
            try:
                cursor.execute(
                    f'DELETE FROM {quote_identifier(sink.table, "oracle")} WHERE "ID" IN (:1, :2)',
                    ids,
                )
                cursor.execute(
                    f'DELETE FROM {quote_identifier(sink.options["ledger"], "oracle")} WHERE "WRITE_KEY" = :1',
                    (context.identity.run_id + ":out",),
                )
                native.commit()
            finally:
                cursor.close()
        finally:
            native.close()
