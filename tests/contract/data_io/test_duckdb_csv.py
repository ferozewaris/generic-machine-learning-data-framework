import json
import shutil
from pathlib import Path

import duckdb
import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.config import OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity


def context(connection):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        engine_session=connection,
        allowed_capabilities=[
            "duckdb_csv_read",
            "duckdb_csv_write_new",
            "duckdb_csv_write_overwrite",
        ],
    )


def source(path):
    return SourceSpec(
        id="raw",
        connector="csv",
        location=str(path),
        columns={"id": "int64", "value": "float64", "text": "string"},
        options={"encoding": "utf-8", "delimiter": ",", "null_values": ["NULL"]},
    )


def output(path, mode="error_if_exists"):
    return OutputSpec(
        id="out",
        dataset="raw",
        connector="csv",
        location=str(path),
        mode=mode,
        options={"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
    )


def recipe(tmp_path):
    folder = tmp_path / "recipe"
    shutil.copytree(Path(__file__).parents[3] / "examples/data-only", folder)
    path = folder / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["engine"] = "duckdb"
    path.write_text(yaml.safe_dump(values))
    return path


def test_duckdb_native_csv_round_trip_and_atomic_protection(tmp_path):
    from gmldf.core.local_files import WriteFailure
    from gmldf.data_io.duckdb_csv import DuckDBCSVReader, DuckDBCSVWriter

    path = tmp_path / "input.csv"
    path.write_text('id,value,text\n1,1.5,"hello, world"\nNULL,NULL,NULL\n')
    with duckdb.connect() as connection:
        ctx = context(connection)
        dataset = DuckDBCSVReader().read(source(path), ctx)
        assert dataset.handle.fetchall() == [(1, 1.5, "hello, world"), (None, None, None)]
        receipt = DuckDBCSVWriter().write(dataset, output(tmp_path / "out.csv"), ctx)
        assert receipt.commit_status == "committed" and receipt.row_count == 2
        restored = DuckDBCSVReader().read(source(tmp_path / "out.csv"), ctx)
        assert restored.handle.fetchall() == dataset.handle.fetchall()
        before = (tmp_path / "out.csv").read_bytes()
        with pytest.raises(WriteFailure) as caught:
            DuckDBCSVWriter().write(dataset, output(tmp_path / "out.csv"), ctx)
        assert caught.value.receipt.commit_status == "not_committed"
        assert (tmp_path / "out.csv").read_bytes() == before


@pytest.mark.parametrize(
    "content", ["id,value,text\n1,2\n", "id,value,text\n1,NaN,a\n", "id,id,text\n1,2,a\n"]
)
def test_duckdb_csv_rejects_bad_rows_types_and_headers(tmp_path, content):
    from gmldf.data_io.duckdb_csv import DuckDBCSVReader

    path = tmp_path / "input.csv"
    path.write_text(content)
    with duckdb.connect() as connection:
        with pytest.raises(FrameworkError) as caught:
            DuckDBCSVReader().read(source(path), context(connection))
        assert caught.value.error.code == "DATA_INVALID"


def test_public_runtime_closes_only_its_owned_in_memory_connection(tmp_path, monkeypatch):
    path = recipe(tmp_path)
    connect = duckdb.connect
    created = []

    def capture(*args, **kwargs):
        connection = connect(*args, **kwargs)
        assert (
            connection.sql("SELECT current_setting('enable_external_access')").fetchall()[0][0]
            is False
        )
        created.append(connection)
        return connection

    monkeypatch.setattr(duckdb, "connect", capture)
    result = run(path, context=HostContext(run_id="owned"))
    assert result.status == "succeeded", result.errors
    assert len(created) == 1
    with pytest.raises(duckdb.ConnectionException):
        created[0].sql("SELECT 1").fetchall()
    assert (
        path.parent / "runs/result.csv"
    ).read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"
    assert result.identity.environment["duckdb"] == "2.0.0"
    assert result.identity.environment["duckdb_timezone"]


def test_public_runtime_preserves_borrowed_connection_state_and_pending_results(tmp_path):
    path = recipe(tmp_path)
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE sentinel AS SELECT 7 AS id")
        connection.execute("SET TimeZone='Pacific/Auckland'")
        timezone = connection.sql("SELECT current_setting('TimeZone')").fetchall()
        connection.execute("SELECT 42")
        result = run(
            path,
            context=HostContext(
                run_id="borrowed", engine_session=connection, session_engine="duckdb"
            ),
        )
        assert result.status == "succeeded", result.errors
        assert connection.fetchall() == [(42,)]
        assert connection.sql("SELECT * FROM sentinel").fetchall() == [(7,)]
        assert connection.sql("SELECT current_setting('TimeZone')").fetchall() == timezone
        assert json.loads(
            (path.parent / "runs/borrowed/result.json").read_text()
        ) == result.model_dump(mode="json")


def test_duckdb_append_preflight_rejects_before_owned_connection_creation(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preflight opened an owned session")

    monkeypatch.setattr(duckdb, "connect", forbidden)
    values = {
        "schema_version": 1,
        "name": "duckdb",
        "kind": "data",
        "engine": "duckdb",
        "execution": {"profile": "local"},
        "sources": [source(tmp_path / "missing.csv").model_dump()],
        "steps": [],
        "outputs": [output(tmp_path / "out.csv", "append").model_dump()],
    }
    with pytest.raises(FrameworkError) as caught:
        run(values, context=HostContext(base_dir=tmp_path))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "outputs.0.connector"
    assert not (tmp_path / "runs").exists()


def test_duckdb_csv_boolean_date_and_aware_timestamp_round_trip(tmp_path):
    from datetime import timezone

    from gmldf.data_io.duckdb_csv import DuckDBCSVReader, DuckDBCSVWriter

    path = tmp_path / "temporal.csv"
    path.write_text("flag,date,when\ntrue,2024-01-01,2024-01-01T01:00:00+0100\nNULL,NULL,NULL\n")
    formats = {"date": "%Y-%m-%d", "when": "%Y-%m-%dT%H:%M:%S%z"}
    src = SourceSpec(
        id="raw",
        connector="csv",
        location=str(path),
        columns={"flag": "boolean", "date": "date", "when": "timestamp"},
        options={
            "encoding": "utf-8",
            "delimiter": ",",
            "null_values": ["NULL"],
            "date_formats": formats,
            "utc": True,
        },
    )
    sink = output(tmp_path / "out.csv").model_copy(
        update={"options": {**output(path).options, "date_formats": formats}}
    )
    with duckdb.connect() as session:
        ctx = context(session)
        first = DuckDBCSVReader().read(src, ctx)
        assert first.handle.fetchall()[0][0] is True
        assert first.handle.fetchall()[0][2].astimezone(timezone.utc).hour == 0
        DuckDBCSVWriter().write(first, sink, ctx)
        assert "2024-01-01T00:00:00+0000" in (tmp_path / "out.csv").read_text()
        restored = DuckDBCSVReader().read(
            src.model_copy(update={"location": str(tmp_path / "out.csv")}), ctx
        )
        assert restored.handle.fetchall() == first.handle.fetchall()


@pytest.mark.parametrize("stop", ["failed", "cancelled"])
def test_duckdb_owned_session_closes_after_failure_or_cancellation(tmp_path, monkeypatch, stop):
    path = recipe(tmp_path)
    if stop == "failed":
        (path.parent / "input.csv").unlink()
    connect = duckdb.connect
    created = []

    def capture(*args, **kwargs):
        connection = connect(*args, **kwargs)
        created.append(connection)
        return connection

    monkeypatch.setattr(duckdb, "connect", capture)
    result = run(path, context=HostContext(run_id="stop", cancelled=lambda: stop == "cancelled"))
    assert result.status == stop
    assert result.writes == [] and len(created) == 1
    with pytest.raises(duckdb.ConnectionException):
        created[0].sql("SELECT 1").fetchall()


def test_duckdb_cli_runs_without_importing_other_dataframe_backends(tmp_path):
    import subprocess
    import sys

    path = recipe(tmp_path)
    script = """
import importlib.abc,sys
class NativeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'pandas','numpy','pyarrow','polars'}: raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,NativeOnly())
from gmldf.__main__ import main
result=main(['run','--config',sys.argv[1],'--run-id','cli','--output-dir','runs'])
assert not any(n.split('.')[0] in {'pandas','numpy','pyarrow','polars'} for n in sys.modules)
raise SystemExit(result)
"""
    response = subprocess.run(
        [sys.executable, "-I", "-c", script, str(path)], capture_output=True, text=True
    )
    assert response.returncode == 0, response.stderr
    assert json.loads(response.stdout)["status"] == "succeeded"
    assert (
        path.parent / "runs/result.csv"
    ).read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"
