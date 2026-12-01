"""Run the documented public commands with fresh synthetic inputs/destinations."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gmldf import HostContext, run

ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    completed = subprocess.run(
        [sys.executable, *map(str, args)], capture_output=True, text=True, timeout=180
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def test_documented_data_python_and_cli_invocations(tmp_path):
    for entry in ("python", "cli"):
        folder = tmp_path / entry
        shutil.copytree(ROOT / "examples/data-only", folder)
        config = folder / "workflow.yaml"
        report = json.loads(command("-m", "gmldf", "validate", "--config", config))
        assert report["capabilities_checked"] is False
        if entry == "python":
            result = run(config, context=HostContext(run_id="python_demo", output_dir=Path("runs")))
            assert result.status == "succeeded", result.errors
        else:
            command(
                "-m",
                "gmldf",
                "run",
                "--config",
                config,
                "--profile",
                "local",
                "--run-id",
                "data_demo",
                "--output-dir",
                "runs",
            )
        assert (folder / "runs/result.csv").read_text().splitlines() == [
            "record_id,amount",
            "a,1.25",
            "b,2.5",
            "c,NULL",
        ]
        run_id = "python_demo" if entry == "python" else "data_demo"
        persisted = json.loads((folder / "runs" / run_id / "result.json").read_text())
        assert persisted["status"] == "succeeded"
        assert persisted["source_versions"] == {"raw": None}


@pytest.mark.parametrize("entry", ["python", "cli"])
def test_documented_training_and_trusted_inference_commands(tmp_path, entry):
    recipe = ROOT / "examples/forecasting"
    for name in ("workflow.yaml", "inference.yaml"):
        shutil.copy2(recipe / name, tmp_path / name)
    command(recipe / "generate.py", "--output-dir", tmp_path / "generated")
    if entry == "python":
        result = run(
            tmp_path / "workflow.yaml",
            context=HostContext(run_id="forecast-csv", output_dir=Path("runs")),
        )
        assert result.status == "succeeded", result.errors
    else:
        command(
            "-m",
            "gmldf",
            "run",
            "--config",
            tmp_path / "workflow.yaml",
            "--run-id",
            "forecast-csv",
            "--output-dir",
            "runs",
        )
    trained = json.loads((tmp_path / "runs/forecast-csv/result.json").read_text())
    assert trained["status"] == "succeeded"
    model = trained["training"]["model"]
    assert model == trained["training"]["evaluated_model"]
    assert {trial["algorithm"] for trial in trained["training"]["candidates"]} == {
        "naive.last",
        "statsmodels.arima",
    }
    config = tmp_path / "inference.yaml"
    values = yaml.safe_load(config.read_text())
    values["model"]["uri"] = model["uri"]
    config.write_text(yaml.safe_dump(values))
    if entry == "python":
        result = run(
            config,
            context=HostContext(
                run_id="future-csv",
                output_dir=Path("runs"),
                trusted_artifact_roots=[tmp_path / "runs/forecast-csv"],
                allow_pickle=True,
            ),
        )
        assert result.status == "succeeded", result.errors
    else:
        command(
            "-m",
            "gmldf",
            "run",
            "--config",
            config,
            "--run-id",
            "future-csv",
            "--output-dir",
            "runs",
            "--trusted-artifact-root",
            "runs/forecast-csv",
            "--allow-pickle",
        )
    inferred = json.loads((tmp_path / "runs/future-csv/result.json").read_text())
    assert inferred["status"] == "succeeded"
    assert inferred["artifacts"] == [model]
    assert len((tmp_path / "future-predictions.csv").read_text().splitlines()) == 29
