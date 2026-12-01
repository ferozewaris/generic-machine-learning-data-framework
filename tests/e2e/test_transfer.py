import json

import polars as pl
import pytest

from gmldf import HostContext, run
from gmldf.core.errors import FrameworkError


def workflow(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        "date,value\n" + "".join(f"2024-01-{day:02d},{day}\n" for day in range(1, 11))
    )
    return {
        "schema_version": 1,
        "name": "explicit-transfer",
        "kind": "train",
        "engine": "polars",
        "execution": {"profile": "local"},
        "input_dataset": "prepared",
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": str(source),
                "columns": {"date": "timestamp", "value": "float64"},
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_values": ["NULL"],
                    "date_formats": {"date": "%Y-%m-%d"},
                    "utc": True,
                },
            }
        ],
        "steps": [
            {
                "id": "prepared",
                "operation": "select",
                "inputs": ["raw"],
                "params": {"columns": ["date", "value"]},
            }
        ],
        "outputs": [
            {
                "id": "native",
                "dataset": "prepared",
                "connector": "csv",
                "location": str(tmp_path / "native.csv"),
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_value": "NULL",
                    "date_formats": {"date": "%Y-%m-%d"},
                },
            },
            {
                "id": "predicted",
                "dataset": "ml.test_predictions",
                "connector": "csv",
                "location": str(tmp_path / "predictions.csv"),
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_value": "NULL",
                    "date_formats": {"timestamp": "%Y-%m-%d"},
                },
            },
        ],
        "ml": {
            "task": "forecasting",
            "target": "value",
            "time_column": "date",
            "frequency": "D",
            "horizon": 2,
            "algorithms": [{"name": "naive.last"}],
            "evaluation": {"metric": "mae"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
            "input_transfer": {
                "enabled": True,
                "source_engine": "polars",
                "target_engine": "pandas",
                "max_rows": 10,
                "max_bytes": 10000,
            },
            "split": {
                "method": "temporal_holdout",
                "train_end": "2024-01-06T00:00:00Z",
                "validation_end": "2024-01-08T00:00:00Z",
                "test_end": "2024-01-10T00:00:00Z",
            },
        },
    }


def test_explicit_transfer_runs_only_listed_training_and_keeps_native_outputs(tmp_path):
    values = workflow(tmp_path)
    result = run(
        values,
        context=HostContext(run_id="transfer", base_dir=tmp_path, output_dir=tmp_path / "runs"),
    )
    assert result.status == "succeeded", result.errors
    assert result.training.predictions.engine == "pandas"
    assert result.training.assessment.test_score == pytest.approx(1.5)
    assert [trial.algorithm for trial in result.trials] == ["naive.last"]
    assert [stage.status for stage in result.stages if stage.stage_id == "input_transfer"] == [
        "succeeded"
    ]
    assert {receipt.output_id for receipt in result.writes} == {"native", "predicted"}
    assert pl.read_csv(tmp_path / "native.csv").height == 10
    assert pl.read_csv(tmp_path / "predictions.csv")["prediction"].to_list() == [8.0, 8.0]
    records = [
        json.loads(line)
        for line in (tmp_path / "runs/transfer/events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["stage_id"] == "materialization" and event["engine"] == "pandas" for event in records
    )
    assert any(event["stage_id"] == "step_0" and event["engine"] == "polars" for event in records)
    assert (
        json.loads((tmp_path / "runs/transfer/identity.json").read_text())["environment"]["pyarrow"]
        == "26.0.1"
    )


def test_oversize_transfer_skips_training_and_predictions_but_keeps_independent_native_output(
    tmp_path,
):
    values = workflow(tmp_path)
    values["ml"]["input_transfer"]["max_rows"] = 9
    result = run(
        values,
        context=HostContext(run_id="bounded", base_dir=tmp_path, output_dir=tmp_path / "runs"),
    )
    assert result.status == "failed" and any(
        error.code == "RESOURCE_LIMIT" for error in result.errors
    )
    assert result.training is None and not result.artifacts
    assert [
        (s.stage_id, s.status)
        for s in result.stages
        if s.stage_id in {"input_transfer", "training", "output_1"}
    ] == [("input_transfer", "failed"), ("training", "skipped"), ("output_1", "skipped")]
    assert [receipt.output_id for receipt in result.writes] == ["native"]
    assert not (tmp_path / "predictions.csv").exists()


@pytest.mark.parametrize("target,enabled", [("pandas", False), ("duckdb", True)])
def test_unsupported_or_disabled_transfer_rejects_before_source_and_run_reservation(
    tmp_path, target, enabled
):
    values = workflow(tmp_path)
    values["ml"]["input_transfer"].update(target_engine=target, enabled=enabled)
    (tmp_path / "input.csv").unlink()
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        run(
            values,
            context=HostContext(run_id="denied", base_dir=tmp_path, output_dir=tmp_path / "runs"),
        )
    assert not (tmp_path / "runs").exists()
