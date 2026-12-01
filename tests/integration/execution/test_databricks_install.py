"""Runs only inside an explicitly approved existing Databricks host."""

import json
import os
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]


def test_existing_host_installation(request, tmp_path):
    if os.environ.get("GMLDF_TEST_DATABRICKS_HOST_APPROVED") != "1":
        pytest.fail(
            "an approved existing Databricks host and explicit session fixture are required"
        )
    workspace = os.environ.get("GMLDF_TEST_DATABRICKS_HOST_WORKSPACE")
    if not workspace:
        pytest.fail("explicit approved Databricks workspace hostname required")
    session = request.getfixturevalue("provided_databricks_session")
    report = runpy.run_path(str(ROOT / "examples/environments/databricks/install.py"))[
        "installation_report"
    ](session, workspace=workspace)
    assert report["environment"]["spark_runtime"] == report["environment"]["pyspark"]
    assert report["scope"] == "installation_only"
    (tmp_path / "installation.json").write_text(json.dumps(report, sort_keys=True))
