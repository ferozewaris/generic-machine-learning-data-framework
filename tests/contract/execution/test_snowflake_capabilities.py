"""Local Snowflake host boundaries; no claim of executing inside a warehouse."""

import runpy
from pathlib import Path

import pytest

from gmldf import HostContext, run
from gmldf.core.errors import FrameworkError

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "examples/environments/snowflake/run.py"


def test_service_token_resolver_reads_only_named_bounded_rotating_file(tmp_path):
    module = runpy.run_path(str(SCRIPT))
    path = tmp_path / "token"
    path.write_text("first-token\n")
    resolver = module["read_service_token"]
    assert resolver("snowflake_service_token", token_path=path) == "first-token"
    path.write_text("rotated-token")
    assert resolver("snowflake_service_token", token_path=path) == "rotated-token"
    with pytest.raises(FrameworkError):
        resolver("unapproved_reference", token_path=path)
    path.write_bytes(b"x" * 65537)
    with pytest.raises(FrameworkError):
        resolver("snowflake_service_token", token_path=path)


def test_service_example_calls_public_api_with_lazy_token_resolution(tmp_path, monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    calls = []

    def invoke(config, *, context):
        calls.append(context)
        return "result"

    monkeypatch.setitem(module["run_workflow"].__globals__, "run", invoke)
    assert (
        module["run_workflow"](
            {}, run_id="snowflake_host", output_dir=tmp_path, token_path=tmp_path / "not_read_yet"
        )
        == "result"
    )
    assert calls[0].engine_session is None and calls[0].credential_resolver is not None


@pytest.mark.parametrize("engine", ["pandas", "polars", "duckdb", "spark"])
def test_unverified_or_incompatible_snowflake_pairs_reject_before_identity(tmp_path, engine):
    from gmldf.core.config import ConnectionSpec

    connection = ConnectionSpec(
        options={
            "mode": "external",
            "account": "example-test",
            "warehouse": "TEST_WH",
            "role": "TEST_ROLE",
        },
        credential_refs={"username": "user_ref", "token": "token_ref"},
    )
    config = {
        "schema_version": 1,
        "name": "host_guard",
        "kind": "data",
        "engine": engine,
        "execution": {"profile": "local"},
        "connections": {"sf": connection.model_dump()},
        "sources": [
            {
                "id": "raw",
                "connector": "snowflake",
                "connection": "sf",
                "table": "DB.PUBLIC.ITEMS",
                "columns": {"ID": "int64"},
                "options": {"max_rows": 2, "max_bytes": 10000},
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "out",
                "dataset": "raw",
                "connector": "snowflake",
                "connection": "sf",
                "table": "DB.PUBLIC.NEW_RESULTS",
                "options": {"max_rows": 2, "max_bytes": 10000},
            }
        ],
    }

    def forbidden(ref):
        pytest.fail("unsupported pair resolved a credential")

    with pytest.raises(FrameworkError) as error:
        run(
            config, context=HostContext(output_dir=tmp_path / "runs", credential_resolver=forbidden)
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("name,kind", [("data", "data"), ("train", "train")])
def test_service_templates_keep_native_identity_and_explicit_processing_engine(name, kind):
    from gmldf.core.config import load_config

    config = load_config(ROOT / f"examples/environments/snowflake/{name}.yaml")
    assert config.kind == kind and config.engine == "pandas"
    assert config.connections["warehouse"].options["mode"] == "native"
    assert config.connections["warehouse"].credential_refs == {"token": "snowflake_service_token"}
