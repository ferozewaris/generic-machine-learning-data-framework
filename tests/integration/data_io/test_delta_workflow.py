"""Public config-driven local Delta data workflow with all eight processing operations."""

import json

import pytest

from gmldf import HostContext, run

pytestmark = pytest.mark.integration


def test_public_delta_workflow_persists_processed_results_and_runtime_provenance(
    delta_spark, tmp_path
):
    left, right, target = (tmp_path / name for name in ("left", "right", "target"))
    delta_spark.createDataFrame(
        [(1, "a", "1"), (2, None, "2"), (3, "a", "3")], "ID long, LABEL string, VALUE string"
    ).write.format("delta").save(str(left))
    delta_spark.createDataFrame(
        [(1, "x"), (2, "y"), (3, "z")], "ID long, KIND string"
    ).write.format("delta").save(str(right))
    config = {
        "schema_version": 1,
        "name": "delta_data",
        "kind": "data",
        "engine": "spark",
        "execution": {"profile": "local"},
        "sources": [
            {
                "id": "left",
                "connector": "delta",
                "location": left.as_uri(),
                "columns": {"ID": "int64", "LABEL": "string", "VALUE": "string"},
                "options": {"version": 0},
            },
            {
                "id": "right",
                "connector": "delta",
                "location": right.as_uri(),
                "columns": {"ID": "int64", "KIND": "string"},
                "options": {"version": 0},
            },
        ],
        "steps": [
            {
                "id": "filled",
                "operation": "fill",
                "inputs": ["left"],
                "params": {"values": {"LABEL": "missing"}},
            },
            {
                "id": "casted",
                "operation": "cast",
                "inputs": ["filled"],
                "params": {"columns": {"VALUE": "float64"}},
            },
            {
                "id": "filtered",
                "operation": "filter",
                "inputs": ["casted"],
                "params": {"column": "VALUE", "operator": "ge", "value": 2},
            },
            {
                "id": "selected",
                "operation": "select",
                "inputs": ["filtered"],
                "params": {"columns": ["ID", "LABEL", "VALUE"]},
            },
            {
                "id": "renamed",
                "operation": "rename",
                "inputs": ["selected"],
                "params": {"columns": {"VALUE": "AMOUNT"}},
            },
            {
                "id": "joined",
                "operation": "join",
                "inputs": ["renamed", "right"],
                "params": {"keys": ["ID"], "how": "inner"},
            },
            {
                "id": "totals",
                "operation": "aggregate",
                "inputs": ["joined"],
                "params": {
                    "by": ["LABEL"],
                    "aggregations": {
                        "TOTAL": {"column": "AMOUNT", "function": "sum"},
                        "N": {"column": "ID", "function": "count"},
                    },
                },
            },
            {
                "id": "ordered",
                "operation": "sort",
                "inputs": ["totals"],
                "params": {"by": ["LABEL"]},
            },
        ],
        "outputs": [
            {"id": "out", "dataset": "ordered", "connector": "delta", "location": target.as_uri()}
        ],
    }
    result = run(
        config,
        context=HostContext(
            run_id="delta_public",
            output_dir=tmp_path / "runs",
            engine_session=delta_spark,
            session_engine="spark",
        ),
    )
    assert result.status == "succeeded", result.model_dump_json()
    assert sorted(
        tuple(row) for row in delta_spark.read.format("delta").load(str(target)).collect()
    ) == [("a", 3.0, 1), ("missing", 2.0, 1)]
    persisted = json.loads((tmp_path / "runs" / "delta_public" / "result.json").read_text())
    assert persisted["identity"]["environment"]["pyspark"] == "4.2.0"
    assert persisted["identity"]["environment"]["delta-spark"] == "4.4.1"
    assert set(persisted["source_versions"]) == {"left", "right"}
    assert all(
        json.loads(version)["version"] == 0 and json.loads(version)["table_id"]
        for version in persisted["source_versions"].values()
    )
    assert not delta_spark.sparkContext._jsc.sc().isStopped()
