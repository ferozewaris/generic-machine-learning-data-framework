"""Opt-in, read-only evidence against an operator-owned synthetic SQL table."""

import os
from decimal import Decimal
from pathlib import Path

import pytest

from gmldf.core.config import ConnectionSpec, SourceSpec
from gmldf.core.types import RunContext, RunIdentity
from gmldf.data_io.sqlserver import connect_sqlserver, read_table

pytestmark = pytest.mark.integration


def test_sqlserver_existing_synthetic_table(tmp_path):
    if os.environ.get("GMLDF_TEST_SQLSERVER_APPROVED") != "1":
        pytest.fail("an explicitly approved existing SQL Server/table/identity is required")
    names = {
        "server": "GMLDF_TEST_SQLSERVER_HOST",
        "database": "GMLDF_TEST_SQLSERVER_DATABASE",
        "table": "GMLDF_TEST_SQLSERVER_TABLE",
        "username": "GMLDF_TEST_SQLSERVER_USERNAME",
        "password": "GMLDF_TEST_SQLSERVER_PASSWORD",
    }
    if any(not os.environ.get(name) for name in names.values()):
        pytest.fail("approved SQL Server settings and secret environment values are missing")
    connection = ConnectionSpec(
        options={key: os.environ[names[key]] for key in ("server", "database")},
        credential_refs={key: names[key] for key in ("username", "password")},
    )
    source = SourceSpec(
        id="synthetic",
        connector="sqlserver",
        connection="db",
        table=os.environ[names["table"]],
        columns={"id": "int64", "amount": "decimal", "label": "string"},
        options={
            "max_rows": 2,
            "max_bytes": 10000,
            "timeout_seconds": 10,
            "consistency": "limited",
        },
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="sqlserver_read",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=Path(tmp_path).as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    result = read_table(connect_sqlserver, connection, source, context)
    assert result.row_count == 2
    records = sorted(result.handle.to_dict("records"), key=lambda row: row["id"])
    assert records == [
        {"id": 1, "amount": Decimal("123.450"), "label": "λ"},
        {"id": 2, "amount": None, "label": "empty"},
    ]
    assert '"consistency":"limited"' in result.source_version
