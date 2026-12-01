"""Real service-container public invocation; no compute/service lifecycle calls."""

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
def test_existing_snowflake_container_public_invocation(kind):
    prefix = "GMLDF_TEST_SNOWFLAKE_HOST_"
    required = (kind.upper() + "_CONFIG", "OUTPUT_ROOT", "RESULT_TABLE_PREFIX", "HOST_ID")
    if (
        os.environ.get(prefix + "APPROVED") != "1"
        or any(not os.environ.get(prefix + name) for name in required)
        or not os.environ.get("SNOWFLAKE_HOST")
        or not os.environ.get("SNOWFLAKE_ACCOUNT")
    ):
        pytest.fail(
            "approved existing Snowflake container, configs, isolated tables and durable output root required"
        )
    path = Path(os.environ[prefix + kind.upper() + "_CONFIG"])
    config = load_config(path)
    assert config.engine == "pandas" and config.kind == kind
    assert all(
        connection.options.get("mode") == "native" for connection in config.connections.values()
    )
    assert all(source.connector == "snowflake" for source in config.sources)
    assert all(
        output.connector == "snowflake"
        and output.mode == "error_if_exists"
        and output.table.startswith(os.environ[prefix + "RESULT_TABLE_PREFIX"])
        for output in config.outputs
    )
    root = Path(os.environ[prefix + "OUTPUT_ROOT"])
    run_id = "snowflake_" + uuid4().hex
    invoke = runpy.run_path(str(ROOT / "examples/environments/snowflake/run.py"))["run_workflow"]
    result = invoke(
        path,
        run_id=run_id,
        output_dir=root,
        token_path=Path(os.environ.get(prefix + "TOKEN_PATH", "/snowflake/session/token")),
    )
    assert result.status == "succeeded", result.model_dump_json()
    saved = json.loads((root / run_id / "result.json").read_text())
    assert saved == result.model_dump(mode="json")
    assert saved["identity"]["environment"]["snowflake-connector-python"] == "5.2.0"
    assert result.writes and all(
        receipt.commit_status == "committed" and receipt.commit_id for receipt in result.writes
    )
    if kind == "train":
        assert result.trials and result.artifacts
    (root / run_id / "host-evidence.json").write_text(
        json.dumps(
            {
                "operator_host_id": os.environ[prefix + "HOST_ID"],
                "host_kind": "snowflake_service_container",
                "account": os.environ["SNOWFLAKE_ACCOUNT"],
                "hostname": os.environ["SNOWFLAKE_HOST"],
                "environment": saved["identity"]["environment"],
            },
            sort_keys=True,
        )
    )
