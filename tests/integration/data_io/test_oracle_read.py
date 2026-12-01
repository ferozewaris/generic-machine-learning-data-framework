"""Opt-in read-only Oracle TCPS evidence using an operator-provided synthetic table."""

import os
from datetime import datetime
from decimal import Decimal

import pytest

from gmldf.core.config import ConnectionSpec, SourceSpec
from gmldf.core.types import RunContext, RunIdentity
from gmldf.data_io.oracle import connect_oracle, read_table

pytestmark = pytest.mark.integration


def test_existing_synthetic_oracle_table(tmp_path):
    if os.environ.get("GMLDF_TEST_ORACLE_APPROVED") != "1":
        pytest.fail("an explicitly approved existing Oracle TCPS table/identity is required")
    names = {
        key: "GMLDF_TEST_ORACLE_" + key.upper()
        for key in ("host", "service_name", "table", "username", "password")
    }
    if any(not os.environ.get(name) for name in names.values()):
        pytest.fail("approved Oracle TCPS settings and secret environment values are required")
    connection = ConnectionSpec(
        options={key: os.environ[names[key]] for key in ("host", "service_name")},
        credential_refs={key: names[key] for key in ("username", "password")},
    )
    source = SourceSpec(
        id="synthetic",
        connector="oracle",
        table=os.environ[names["table"]],
        columns={"ID": "int64", "AMOUNT": "decimal", "LABEL": "string", "HAPPENED": "timestamp"},
        options={
            "max_rows": 2,
            "max_bytes": 10000,
            "timeout_seconds": 10,
            "consistency": "limited",
        },
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="oracle_read",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    result = read_table(connect_oracle, connection, source, context)
    rows = sorted(result.handle.to_dict("records"), key=lambda row: row["ID"])
    assert result.row_count == 2
    assert rows == [
        {
            "ID": 1,
            "AMOUNT": Decimal("12345678901234567890.12345"),
            "LABEL": "λ",
            "HAPPENED": datetime(2026, 1, 1, 12, 30, 45),
        },
        {"ID": 2, "AMOUNT": None, "LABEL": "empty", "HAPPENED": datetime(2026, 1, 2)},
    ]
    assert '"consistency":"limited"' in result.source_version
