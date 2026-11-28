"""Opt-in external SQL reads; native host evidence is a separate gate."""

import os

import pytest

from gmldf.core.config import ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity
from gmldf.data_io.databricks import connect_external, read_external

pytestmark = pytest.mark.integration


def settings(tmp_path, *, denied=False):
    prefix = "GMLDF_TEST_DATABRICKS_"
    required = ("HOST", "HTTP_PATH", "TABLE", "VERSION", "DENIED_TOKEN" if denied else "TOKEN")
    if os.environ.get(prefix + "APPROVED") != "1" or any(
        not os.environ.get(prefix + key) for key in required
    ):
        pytest.fail(
            "approved existing Databricks warehouse, synthetic table/version and identity required"
        )
    token = prefix + ("DENIED_TOKEN" if denied else "TOKEN")
    connection = ConnectionSpec(
        options={
            "mode": "external",
            "server_hostname": os.environ[prefix + "HOST"],
            "http_path": os.environ[prefix + "HTTP_PATH"],
        },
        credential_refs={"access_token": token},
    )
    source = SourceSpec(
        id="synthetic",
        connector="databricks",
        format="delta",
        connection="db",
        table=os.environ[prefix + "TABLE"],
        columns={"ID": "int64", "LABEL": "string"},
        options={
            "version": int(os.environ[prefix + "VERSION"]),
            "max_rows": 2,
            "max_bytes": 10000,
            "timeout_seconds": 10,
        },
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="databricks_read",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        credential_resolver=os.environ.__getitem__,
    )
    return connection, source, context


def test_existing_synthetic_delta_version(tmp_path):
    connection, source, context = settings(tmp_path)
    result = read_external(connect_external, connection, source, context)
    assert sorted(result.handle.to_dict("records"), key=lambda row: row["ID"]) == [
        {"ID": 1, "LABEL": "λ"},
        {"ID": 2, "LABEL": "empty"},
    ]
    assert result.row_count == 2 and '"mode":"external"' in result.source_version


def test_denied_identity_cannot_read_approved_table(tmp_path):
    connection, source, context = settings(tmp_path, denied=True)
    with pytest.raises(FrameworkError):
        read_external(connect_external, connection, source, context)
