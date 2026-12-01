"""Local example contracts do not certify a real Databricks host."""

import runpy
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmldf.core.errors import FrameworkError

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "examples/environments/databricks/install.py"


def test_install_probe_reports_only_explicit_session_and_candidate_dependencies(monkeypatch):
    from gmldf.data_io import databricks

    module = runpy.run_path(str(SCRIPT))
    session = SimpleNamespace(version="4.3.0")
    calls = []

    def native(connection, context):
        calls.append((connection, context.engine_session))
        return session, None

    monkeypatch.setattr(databricks, "native_session", native)
    result = module["installation_report"](session, workspace="dbc-test.cloud.databricks.com")
    assert result["environment"]["pyspark"] == "4.3.0"
    assert result["scope"] == "installation_only" and result["connector_status"] == "planned"
    assert calls[0][1] is session and calls[0][0].options["mode"] == "native"


def test_missing_sdk_has_safe_dependency_hint_before_session_access(monkeypatch):
    module = runpy.run_path(str(SCRIPT))

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setitem(module["installation_report"].__globals__, "version", missing)
    with pytest.raises(FrameworkError) as error:
        module["installation_report"](object(), workspace="dbc-test.cloud.databricks.com")
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert error.value.error.dependency.package == "pyspark"
    assert error.value.error.dependency.reason == "missing"


def test_invocation_example_passes_the_callers_session_without_launch_control(
    tmp_path, monkeypatch
):
    module = runpy.run_path(str(ROOT / "examples/environments/databricks/run.py"))
    calls = []
    result, session = object(), object()

    def invoke(config, *, context):
        calls.append((config, context))
        return result

    monkeypatch.setitem(module["run_workflow"].__globals__, "run", invoke)
    config = {"selected": "config"}
    assert (
        module["run_workflow"](config, session=session, run_id="host_run", output_dir=tmp_path)
        is result
    )
    assert calls[0][0] is config and calls[0][1].engine_session is session
    assert calls[0][1].session_engine == "spark" and calls[0][1].run_id == "host_run"


@pytest.mark.parametrize("name,kind", [("data", "data"), ("train", "train")])
def test_native_host_templates_validate_without_contacting_workspace(name, kind):
    from gmldf.core.config import load_config

    config = load_config(ROOT / f"examples/environments/databricks/{name}.yaml")
    assert config.kind == kind and config.engine == "spark"
    assert all(spec.connector == "databricks" for spec in (*config.sources, *config.outputs))
    assert all(connection.options["mode"] == "native" for connection in config.connections.values())
