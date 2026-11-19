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
    assert [
        event["event"]
        for line in response.stderr.splitlines()
        if (event := json.loads(line))["kind"] == "run"
    ] == [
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


@pytest.fixture
def inference_path(training_path, request):
    from datetime import timedelta

    from gmldf.execution.local import run_local

    algorithm, refit = getattr(request, "param", ("naive.last", False))
    values = yaml.safe_load(training_path.read_text())
    values["ml"]["algorithms"] = [{"name": algorithm}]
    if algorithm == "statsmodels.arima":
        values["ml"]["algorithms"][0]["parameters"] = {"order": [1, 0, 0], "trend": "c"}
    values["ml"]["refit_on_all_data"] = refit
    training_path.write_text(yaml.safe_dump(values))
    training = run_local(training_path, run_id="training", output_dir=Path("runs"))
    assert training.status == "succeeded"
    fit = training.training.refit_fit if refit else training.training.evaluated_fit
    (training_path.parent / "future.csv").write_text(
        "date\n"
        + "".join(
            (fit.cutoff + timedelta(days=i + 1)).strftime("%Y-%m-%d") + "\n" for i in range(3)
        )
    )
    values.update(kind="infer", name="inference-cli", model={"uri": training.training.model.uri})
    values.pop("ml")
    values["sources"][0].update(location="future.csv", columns={"date": "timestamp"})
    values["outputs"][0].update(dataset="ml.predictions", location="future-predictions.csv")
    path = training_path.parent / "inference.yaml"
    path.write_text(yaml.safe_dump(values))
    return path, training, fit


def invoke_inference(path, *options):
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
            "inference",
            "--output-dir",
            "runs",
            *options,
        ],
        cwd=path.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "inference_path",
    [
        ("naive.last", False),
        ("naive.last", True),
        ("statsmodels.arima", False),
        ("statsmodels.arima", True),
    ],
    indirect=True,
)
def test_cli_inference_uses_explicit_trust_and_actual_returned_artifact_origin(inference_path):
    from datetime import timedelta

    import pandas as pd

    path, training, fit = inference_path
    options = ["--trusted-artifact-root", str(path.parent / "runs/training")]
    if training.trials[0].algorithm == "statsmodels.arima":
        options.append("--allow-pickle")
    response = invoke_inference(path, *options)
    assert response.returncode == 0, response.stderr
    result = json.loads(response.stdout)
    assert result["status"] == "succeeded"
    assert result["artifacts"] == [training.training.model.model_dump(mode="json")]
    assert result["trials"] == [] and "training" not in result
    assert json.loads((path.parent / "runs/inference/result.json").read_text()) == result
    output = pd.read_csv(path.parent / "future-predictions.csv")
    assert pd.to_datetime(output["timestamp"], utc=True).to_list() == [
        fit.cutoff + timedelta(days=i + 1) for i in range(3)
    ]
    assert result["writes"][0]["row_count"] == 3


def test_cli_inference_does_not_treat_the_output_root_as_model_trust(inference_path):
    path, _, _ = inference_path
    response = invoke_inference(path)
    assert response.returncode == 2
    assert response.stdout == ""
    assert json.loads(response.stderr.splitlines()[-1])["error"]["code"] == "POLICY_DENIED"
    assert not (path.parent / "runs/inference").exists()
    assert not (path.parent / "future-predictions.csv").exists()


@pytest.mark.parametrize("inference_path", [("statsmodels.arima", False)], indirect=True)
def test_cli_inference_requires_separate_executable_serialization_permission(inference_path):
    path, training, _ = inference_path
    response = invoke_inference(path, "--trusted-artifact-root", str(path.parent / "runs/training"))
    assert response.returncode == 2
    result = json.loads(response.stdout)
    assert result["status"] == "failed"
    assert result["errors"][0]["code"] == "POLICY_DENIED"
    assert result["artifacts"] == [training.training.model.model_dump(mode="json")]
    assert not (path.parent / "future-predictions.csv").exists()


@pytest.mark.parametrize(
    "options", [{"allow_pickle": "false"}, {"trusted_artifact_roots": "/approved"}]
)
def test_python_execution_rejects_ambiguous_trust_parameters_before_work(training_path, options):
    from gmldf.core.config import ConfigError
    from gmldf.execution.local import run_local

    with pytest.raises(ConfigError):
        run_local(training_path, run_id="training", output_dir=Path("runs"), **options)
    assert not (training_path.parent / "runs").exists()
