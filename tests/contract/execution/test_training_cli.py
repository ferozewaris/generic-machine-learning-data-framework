import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def training_path(tmp_path):
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "input.csv").write_text(
        "date,value\n"
        + "".join(
            f"2024-{1 if i < 31 else 2:02}-{i + 1 if i < 31 else i - 30:02},{10 + i * 0.2 + math.sin(i)}\n"
            for i in range(40)
        )
    )
    values = {
        "schema_version": 1,
        "name": "train-cli",
        "kind": "train",
        "engine": "pandas",
        "execution": {"profile": "local"},
        "input_dataset": "raw",
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": "input.csv",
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
        "steps": [],
        "outputs": [
            {
                "id": "predictions",
                "dataset": "ml.test_predictions",
                "connector": "csv",
                "location": "predictions.csv",
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_value": "NULL",
                    "date_formats": {"timestamp": "%Y-%m-%dT%H:%M:%S%z"},
                },
            }
        ],
        "ml": {
            "task": "forecasting",
            "algorithms": [{"name": "naive.last"}],
            "evaluation": {"metric": "mae"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
            "time_column": "date",
            "target": "value",
            "frequency": "D",
            "horizon": 8,
            "split": {
                "method": "temporal_holdout",
                "train_end": "2024-01-24T00:00:00Z",
                "validation_end": "2024-02-01T00:00:00Z",
                "test_end": "2024-02-09T00:00:00Z",
            },
        },
    }
    path = folder / "workflow.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def invoke_training(path):
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "gmldf",
            "run",
            "--config",
            str(path),
            "--run-id",
            "training",
            "--output-dir",
            "runs",
        ],
        cwd=path.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("algorithm", ["naive.last", "statsmodels.arima"])
@pytest.mark.parametrize("refit", [False, True])
def test_cli_training_persists_exact_result_and_selected_immutable_roles(
    training_path, algorithm, refit
):
    values = yaml.safe_load(training_path.read_text())
    values["ml"]["refit_on_all_data"] = refit
    values["ml"]["algorithms"] = [{"name": algorithm}]
    if algorithm == "statsmodels.arima":
        values["ml"]["algorithms"][0]["parameters"] = {"order": [1, 0, 0], "trend": "c"}
    training_path.write_text(yaml.safe_dump(values))
    response = invoke_training(training_path)
    assert response.returncode == 0, response.stderr
    result = json.loads(response.stdout)
    folder = training_path.parent / "runs/training"
    assert json.loads((folder / "result.json").read_text()) == result
    assert json.loads((folder / "identity.json").read_text()) == result["identity"]
    training = result["training"]
    assert result["status"] == "succeeded"
    assert training["model"] == (training["refit_model"] if refit else training["evaluated_model"])
    assert training["assessment"]["model"] == training["evaluated_model"]
    assert len(result["artifacts"]) == (2 if refit else 1)
    assert len(list(folder.glob("*.gmldf.zip"))) == (2 if refit else 1)
    assert result["trials"][0]["algorithm"] == algorithm
    assert result["writes"][0]["row_count"] == 8
    assert (training_path.parent / "predictions.csv").exists()
    assert not (training_path.parent.parent / "predictions.csv").exists()
    assert [json.loads(line)["event"] for line in response.stderr.splitlines()] == [
        "started",
        "succeeded",
    ]


def test_naive_execution_records_only_selected_backend_dependencies(training_path, monkeypatch):
    from gmldf.execution import local

    original = local.version

    def version(package):
        assert package not in {"statsmodels", "scipy", "patsy"}, (
            "unlisted backend dependency queried"
        )
        return original(package)

    monkeypatch.setattr(local, "version", version)
    result = local.run_local(training_path, run_id="training", output_dir=Path("runs"))
    assert result.status == "succeeded"
    assert "statsmodels" not in result.identity.environment
    assert result.identity.environment["pandas"] == original("pandas")


def test_required_prediction_output_failure_retains_models_in_cli_result(training_path):
    (training_path.parent / "predictions.csv").write_text("old")
    response = invoke_training(training_path)
    assert response.returncode == 1, response.stderr
    result = json.loads(response.stdout)
    assert result["status"] == "failed"
    assert len(result["artifacts"]) == 1
    assert result["training"] is not None
    assert result["writes"][0]["commit_status"] == "not_committed"
    assert (training_path.parent / "predictions.csv").read_text() == "old"


def test_invalid_training_intent_rejects_before_run_reservation_or_source_read(training_path):
    values = yaml.safe_load(training_path.read_text())
    values["ml"]["horizon"] = 7
    training_path.write_text(yaml.safe_dump(values))
    (training_path.parent / "input.csv").unlink()
    response = invoke_training(training_path)
    assert response.returncode == 2
    assert response.stdout == ""
    assert json.loads(response.stderr.splitlines()[-1])["error"]["code"] == "CONFIG_INVALID"
    assert not (training_path.parent / "runs").exists()
    assert not (training_path.parent / "predictions.csv").exists()
