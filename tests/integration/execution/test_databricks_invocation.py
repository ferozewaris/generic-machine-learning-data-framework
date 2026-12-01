"""Public data/train execution in an operator-provided host; never launches a job."""

import json
import os
import runpy
from pathlib import Path
from uuid import uuid4

import pytest

from gmldf.core.config import load_config

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("kind", ["data", "train"])
def test_existing_host_public_invocation(request, kind):
    prefix = "GMLDF_TEST_DATABRICKS_HOST_"
    required = (kind.upper() + "_CONFIG", "OUTPUT_ROOT", "RESULT_TABLE_PREFIX")
    if os.environ.get(prefix + "APPROVED") != "1" or any(
        not os.environ.get(prefix + key) for key in required
    ):
        pytest.fail(
            "approved existing host, isolated config/table prefix and durable output root required"
        )
    path = Path(os.environ[prefix + kind.upper() + "_CONFIG"])
    config = load_config(path)
    assert config.kind == kind and config.engine == "spark"
    assert all(source.connector == "databricks" for source in config.sources)
    assert all(
        output.connector == "databricks"
        and output.mode == "error_if_exists"
        and output.table.startswith(os.environ[prefix + "RESULT_TABLE_PREFIX"])
        for output in config.outputs
    )
    session = request.getfixturevalue("provided_databricks_session")
    output_root = Path(os.environ[prefix + "OUTPUT_ROOT"])
    run_id = "databricks_" + uuid4().hex
    invoke = runpy.run_path(str(ROOT / "examples/environments/databricks/run.py"))["run_workflow"]
    result = invoke(path, session=session, run_id=run_id, output_dir=output_root)
    assert result.status == "succeeded", result.model_dump_json()
    saved = json.loads((output_root / run_id / "result.json").read_text())
    assert saved == result.model_dump(mode="json")
    assert saved["identity"]["environment"]["pyspark"] == session.version
    assert result.writes and all(
        receipt.commit_status == "committed" and receipt.commit_id for receipt in result.writes
    )
    if kind == "train":
        assert result.trials and result.artifacts
    assert session.range(1).count() == 1
