import json
import subprocess
import sys

import pytest
import yaml

from gmldf.core.config import validate_config
from gmldf.core.errors import FrameworkError


def workflow(tmp_path):
    (tmp_path / "input.csv").write_text("x\n2\n1\n")
    return {
        "schema_version": 1,
        "name": "python",
        "kind": "data",
        "engine": "pandas",
        "execution": {"profile": "local"},
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": "input.csv",
                "columns": {"x": "int64"},
                "options": {"encoding": "utf-8", "delimiter": ",", "null_values": ["NULL"]},
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "out",
                "dataset": "raw",
                "connector": "csv",
                "location": "out.csv",
                "options": {"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
            }
        ],
    }


@pytest.mark.parametrize("form", ["mapping", "spec", "path", "string"])
def test_public_run_shares_runtime_and_persists_result_for_supported_inputs(tmp_path, form):
    from gmldf import HostContext, run

    values = workflow(tmp_path)
    config = values
    if form == "spec":
        config = validate_config(values)
    elif form in {"path", "string"}:
        config = tmp_path / "workflow.yaml"
        config.write_text(yaml.safe_dump(values))
        if form == "string":
            config = str(config)
    events = []
    context = HostContext(run_id="python", base_dir=tmp_path, event_recorder=events.append)
    result = run(config, context=context)
    assert result.status == "succeeded"
    assert (tmp_path / "out.csv").read_text() == "x\n2\n1\n"
    assert json.loads((tmp_path / "runs/python/result.json").read_text()) == result.model_dump(
        mode="json"
    )
    assert all(e.entry_point == "python" and e.identity == result.identity for e in events)
    assert [e.event for e in events if e.kind == "run"] == ["started", "succeeded"]


def test_public_api_keeps_policy_rejections_before_reservation_or_data_access(tmp_path):
    from gmldf import HostContext, run
    from gmldf.core.policy import Policy

    values = workflow(tmp_path)
    (tmp_path / "input.csv").unlink()
    with pytest.raises(FrameworkError) as caught:
        run(values, context=HostContext(base_dir=tmp_path, policy=Policy(sources=[])))
    assert caught.value.error.code == "POLICY_DENIED"
    assert not (tmp_path / "runs").exists() and not (tmp_path / "out.csv").exists()


def test_public_imports_do_not_load_optional_backends_or_advertise_job_control():
    script = """
import gmldf, sys
from gmldf import HostContext, run
assert callable(run)
assert not any(n.split('.')[0] in {'pandas','numpy','pyspark','sklearn','statsmodels','boto3'} for n in sys.modules)
assert not any(hasattr(gmldf,n) for n in ('submit','job_status','cancel_job'))
"""
    response = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr


def test_public_default_context_uses_caller_directory(tmp_path, monkeypatch):
    from gmldf import run

    monkeypatch.chdir(tmp_path)
    result = run(workflow(tmp_path))
    assert result.status == "succeeded"
    assert (tmp_path / "runs" / result.identity.run_id / "result.json").is_file()
