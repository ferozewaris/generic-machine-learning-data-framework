import json
import shutil
from pathlib import Path

import pytest
import yaml

from gmldf.core.config import OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity


def context():
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[
            "polars_csv_read",
            "polars_csv_write_new",
            "polars_csv_write_overwrite",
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


def test_native_polars_csv_round_trip_is_atomic_and_keeps_typed_nulls(tmp_path):
    from gmldf.data_io.polars_csv import PolarsCSVReader, PolarsCSVWriter

    path = tmp_path / "input.csv"
    path.write_text('id,value,text\n1,1.5,"hello, world"\nNULL,NULL,NULL\n')
    ctx = context()
    dataset = PolarsCSVReader().read(source(path), ctx)
    assert dataset.engine == "polars" and dataset.row_count == 2
    assert dataset.handle.rows() == [(1, 1.5, "hello, world"), (None, None, None)]
    receipt = PolarsCSVWriter().write(dataset, output(tmp_path / "out.csv"), ctx)
    assert receipt.commit_status == "committed" and receipt.row_count == 2
    restored = PolarsCSVReader().read(source(tmp_path / "out.csv"), ctx)
    assert restored.handle.rows() == dataset.handle.rows()
    assert json.loads(receipt.model_dump_json())["retry_safety"] == "never"


@pytest.mark.parametrize(
    "content", ["id,value,text\n1,2\n", "id,value,text\n1,NaN,a\n", "id,id,text\n1,2,a\n"]
)
def test_polars_csv_rejects_malformed_rows_types_and_duplicate_headers(tmp_path, content):
    from gmldf.data_io.polars_csv import PolarsCSVReader

    path = tmp_path / "input.csv"
    path.write_text(content)
    with pytest.raises(FrameworkError) as caught:
        PolarsCSVReader().read(source(path), context())
    assert caught.value.error.code == "DATA_INVALID"


def test_polars_csv_collision_keeps_existing_destination_and_returns_safe_receipt(tmp_path):
    from gmldf.core.local_files import WriteFailure
    from gmldf.data_io.polars_csv import PolarsCSVReader, PolarsCSVWriter

    path = tmp_path / "input.csv"
    path.write_text("id,value,text\n1,2,a\n")
    target = tmp_path / "out.csv"
    target.write_text("prior")
    with pytest.raises(WriteFailure) as caught:
        PolarsCSVWriter().write(
            PolarsCSVReader().read(source(path), context()), output(target), context()
        )
    assert caught.value.receipt.commit_status == "not_committed"
    assert target.read_text() == "prior"


def test_public_api_selects_polars_from_config_without_querying_other_backends(
    tmp_path, monkeypatch
):
    from gmldf import HostContext, run
    from gmldf.execution import local

    recipe = tmp_path / "recipe"
    shutil.copytree(Path(__file__).parents[3] / "examples/data-only", recipe)
    path = recipe / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["engine"] = "polars"
    path.write_text(yaml.safe_dump(values))
    original = local.version

    def version(package):
        assert package not in {"pandas", "numpy", "statsmodels", "pyarrow"}
        return original(package)

    monkeypatch.setattr(local, "version", version)
    result = run(path, context=HostContext(run_id="native"))
    assert result.status == "succeeded", result.errors
    assert (recipe / "runs/result.csv").read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"
    assert result.identity.environment["polars"] == "2.1.0"
    assert "pandas" not in result.identity.environment


def test_polars_csv_boolean_dates_and_utc_timestamps_round_trip(tmp_path):
    from gmldf.data_io.polars_csv import PolarsCSVReader, PolarsCSVWriter

    path = tmp_path / "temporal.csv"
    path.write_text("flag,date,when\ntrue,2024-01-01,2024-01-01T01:00:00+0100\nNULL,NULL,NULL\n")
    columns = {"flag": "boolean", "date": "date", "when": "timestamp"}
    formats = {"date": "%Y-%m-%d", "when": "%Y-%m-%dT%H:%M:%S%z"}
    src = SourceSpec(
        id="raw",
        connector="csv",
        location=str(path),
        columns=columns,
        options={
            "encoding": "utf-8",
            "delimiter": ",",
            "null_values": ["NULL"],
            "date_formats": formats,
            "utc": True,
        },
    )
    dataset = PolarsCSVReader().read(src, context())
    assert dataset.handle["flag"].to_list() == [True, None]
    assert dataset.handle["when"][0].hour == 0
    sink = output(tmp_path / "temporal-out.csv").model_copy(
        update={"options": {**output(path).options, "date_formats": formats}}
    )
    PolarsCSVWriter().write(dataset, sink, context())
    restored = PolarsCSVReader().read(
        src.model_copy(update={"location": str(tmp_path / "temporal-out.csv")}), context()
    )
    assert restored.handle.rows() == dataset.handle.rows()


@pytest.mark.parametrize("collision", ["string", "decimal"])
def test_polars_csv_null_token_collisions_reject_before_publication(tmp_path, collision):
    import polars as pl

    from gmldf.data_io.polars_csv import PolarsCSVReader, PolarsCSVWriter

    path = tmp_path / "input.csv"
    path.write_text("id,value,text\n1,1.5,a\n")
    dataset = PolarsCSVReader().read(source(path), context())
    sink = output(tmp_path / "out.csv")
    if collision == "string":
        dataset = dataset.with_handle(dataset.handle.with_columns(pl.lit("NULL").alias("text")))
    else:
        sink = sink.model_copy(
            update={"options": {**sink.options, "decimal": ",", "null_value": "1,5"}}
        )
    with pytest.raises(FrameworkError) as caught:
        PolarsCSVWriter().write(dataset, sink, context())
    assert caught.value.error.code == "DATA_INVALID"
    assert not (tmp_path / "out.csv").exists()


def test_polars_append_rejects_before_missing_source_or_run_reservation(tmp_path):
    from gmldf import HostContext, run

    values = {
        "schema_version": 1,
        "name": "polars",
        "kind": "data",
        "engine": "polars",
        "execution": {"profile": "local"},
        "sources": [source(tmp_path / "missing.csv").model_dump()],
        "steps": [],
        "outputs": [output(tmp_path / "out.csv", mode="append").model_dump()],
    }
    with pytest.raises(FrameworkError) as caught:
        run(values, context=HostContext(base_dir=tmp_path))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert not (tmp_path / "runs").exists()


def test_polars_cli_executes_without_optional_pandas_numpy_or_arrow(tmp_path):
    import subprocess
    import sys

    recipe = tmp_path / "recipe"
    shutil.copytree(Path(__file__).parents[3] / "examples/data-only", recipe)
    path = recipe / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["engine"] = "polars"
    path.write_text(yaml.safe_dump(values))
    script = """
import importlib.abc, sys
class OnlyPolars(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pandas','numpy','pyarrow'}: raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,OnlyPolars())
from gmldf.__main__ import main
result=main(['run','--config',sys.argv[1],'--run-id','cli','--output-dir','runs'])
assert not any(n.split('.')[0] in {'pandas','numpy','pyarrow'} for n in sys.modules)
raise SystemExit(result)
"""
    response = subprocess.run(
        [sys.executable, "-I", "-c", script, str(path)], capture_output=True, text=True
    )
    assert response.returncode == 0, response.stderr
    assert json.loads(response.stdout)["status"] == "succeeded"
    assert (recipe / "runs/result.csv").read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"
