"""Opt-in create-only Snowflake writes under an approved existing schema."""

import os
from uuid import uuid4

import pandas as pd
import pytest

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.snowflake import connect_external, read_table
from gmldf.data_io.snowflake_write import validate_sink, write_table
from gmldf.data_io.sql import quote_identifier

pytestmark = pytest.mark.integration


def test_real_ctas_protects_existing_destination_and_reports_lost_ack(tmp_path):
    prefix = "GMLDF_TEST_SNOWFLAKE_"
    keys = ("ACCOUNT", "WAREHOUSE", "ROLE", "USER", "TOKEN", "RESULT_SCHEMA")
    if os.environ.get(prefix + "WRITE_APPROVED") != "1" or any(
        not os.environ.get(prefix + key) for key in keys
    ):
        pytest.fail(
            "explicit approval for isolated Snowflake CTAS creation and exact cleanup required"
        )
    schema = os.environ[prefix + "RESULT_SCHEMA"]
    if len(schema.split(".")) != 2:
        pytest.fail("explicit existing database.schema required")
    quote_identifier(schema, "snowflake")
    suffix = uuid4().hex
    table = schema + ".GMLDF_" + suffix.upper()
    connection = ConnectionSpec(
        options={
            "mode": "external",
            **{key: os.environ[prefix + key.upper()] for key in ("account", "warehouse", "role")},
        },
        credential_refs={"username": prefix + "USER", "token": prefix + "TOKEN"},
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="sf_" + suffix,
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=2,
        columns=[ColumnSpec(name="ID", dtype="int64"), ColumnSpec(name="LABEL", dtype="string")],
    ).with_handle(
        pd.DataFrame(
            {
                "ID": pd.Series([1, 2], dtype="Int64"),
                "LABEL": pd.Series(["λ", None], dtype="string"),
            }
        )
    )
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="snowflake",
        table=table,
        options={"max_rows": 10, "max_bytes": 10000, "timeout_seconds": 10},
    )
    validate_sink(sink)
    attempted = False

    class LostAck:
        def __init__(self, client):
            self.client = client

        def cursor(self):
            native = self.client.cursor()

            class Cursor:
                def execute(self, *args, **kwargs):
                    native.execute(*args, **kwargs)
                    raise ConnectionError("injected after actual CTAS acknowledgement")

                def close(self):
                    native.close()

            return Cursor()

        def close(self):
            self.client.close()

    try:
        attempted = True
        with pytest.raises(WriteFailure) as failure:
            write_table(
                lambda *args, **kwargs: LostAck(connect_external(*args, **kwargs)),
                connection,
                dataset,
                sink,
                context,
            )
        assert failure.value.receipt.commit_status == "unknown"
        with pytest.raises(WriteFailure):
            write_table(connect_external, connection, dataset, sink, context)
        source = SourceSpec(
            id="created",
            connector="snowflake",
            table=table,
            columns={"ID": "int64", "LABEL": "string"},
            options={"max_rows": 2, "max_bytes": 10000, "timeout_seconds": 10},
        )
        result = read_table(connect_external, connection, source, context)
        assert result.row_count == 2 and result.handle["ID"].tolist() == [1, 2]
        assert result.handle["LABEL"].iloc[0] == "λ" and pd.isna(result.handle["LABEL"].iloc[1])
    finally:
        if attempted:
            from gmldf.data_io.object_store import connect_store

            client = connect_store(connect_external, connection, context, timeout_seconds=10)
            try:
                with client.cursor() as cursor:
                    cursor.execute(
                        "DROP TABLE IF EXISTS " + quote_identifier(table, "snowflake"), timeout=10
                    )
            finally:
                client.close()
