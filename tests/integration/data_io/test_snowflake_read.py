"""Explicit opt-in Snowflake external read/denied identity evidence."""

import os
from datetime import datetime
from decimal import Decimal

import pytest

from gmldf.core.config import ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity
from gmldf.data_io.snowflake import connect_external, read_table

pytestmark = pytest.mark.integration


def settings(tmp_path, *, denied=False):
    prefix = "GMLDF_TEST_SNOWFLAKE_"
    required = (
        "ACCOUNT",
        "WAREHOUSE",
        "ROLE",
        "USER",
        "TABLE",
        "DENIED_TOKEN" if denied else "TOKEN",
    )
    if os.environ.get(prefix + "APPROVED") != "1" or any(
        not os.environ.get(prefix + key) for key in required
    ):
        pytest.fail(
            "approved existing Snowflake synthetic table, warehouse and OAuth identity required"
        )
    connection = ConnectionSpec(
        options={
            "mode": "external",
            **{key: os.environ[prefix + key.upper()] for key in ("account", "warehouse", "role")},
        },
        credential_refs={
            "username": prefix + "USER",
            "token": prefix + ("DENIED_TOKEN" if denied else "TOKEN"),
        },
    )
    source = SourceSpec(
        id="synthetic",
        connector="snowflake",
        table=os.environ[prefix + "TABLE"],
        columns={"ID": "int64", "AMOUNT": "decimal", "LABEL": "string", "HAPPENED": "timestamp"},
        options={"max_rows": 2, "max_bytes": 10000, "timeout_seconds": 10},
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="snowflake_read",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    return connection, source, context


def test_existing_synthetic_table_types_and_empty_result(tmp_path):
    connection, source, context = settings(tmp_path)
    result = read_table(connect_external, connection, source, context)
    assert sorted(result.handle.to_dict("records"), key=lambda row: row["ID"]) == [
        {
            "ID": 1,
            "AMOUNT": Decimal("12345678901234567890.12345"),
            "LABEL": "λ",
            "HAPPENED": datetime(2026, 1, 1),
        },
        {"ID": 2, "AMOUNT": Decimal("1.00000"), "LABEL": "empty", "HAPPENED": datetime(2026, 1, 2)},
    ]
    empty = source.model_copy(update={"options": {**source.options, "filters": {"ID": -1}}})
    assert read_table(connect_external, connection, empty, context).row_count == 0
    assert '"consistency":"statement"' in result.source_version


def test_denied_identity_cannot_read_table(tmp_path):
    connection, source, context = settings(tmp_path, denied=True)
    with pytest.raises(FrameworkError):
        read_table(connect_external, connection, source, context)
