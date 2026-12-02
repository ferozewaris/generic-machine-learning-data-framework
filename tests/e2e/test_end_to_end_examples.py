"""The walkthrough runs all real local recipes and protects previous workspaces."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/end-to-end/run.py"


def test_all_end_to_end_examples_train_reload_and_write_predictions(tmp_path):
    workspace = tmp_path / "walkthrough"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--scenario", "all", "--output-dir", str(workspace)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summaries = json.loads(completed.stdout)
    assert set(summaries) == {
        "data",
        "data-polars",
        "data-duckdb",
        "classification",
        "regression",
        "clustering",
        "forecasting",
    }
    assert json.loads((workspace / "summary.json").read_text()) == summaries
    for name, summary in summaries.items():
        folder = workspace / name
        assert summary["status"] == "succeeded"
        if name.startswith("data"):
            assert (folder / "runs/result.csv").read_text().splitlines() == [
                "record_id,amount",
                "a,1.25",
                "b,2.5",
                "c,NULL",
            ]
            continue
        trained = json.loads((folder / "runs/train/result.json").read_text())
        inferred = json.loads((folder / "runs/infer/result.json").read_text())
        assert trained["status"] == inferred["status"] == "succeeded"
        training = trained["training"]
        assert summary["model"] == training["model"] == training["evaluated_model"]
        assert inferred["artifacts"] == [summary["model"]]
        config = yaml.safe_load((folder / "inference.yaml").read_text())
        assert config["model"]["uri"] == summary["model"]["uri"]
        configured = yaml.safe_load((folder / "workflow.yaml").read_text())
        assert {trial["algorithm"] for trial in training["candidates"]} == {
            candidate["name"] for candidate in configured["ml"]["algorithms"]
        }
        predictions = folder / config["outputs"][0]["location"]
        with predictions.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == (28 if name == "forecasting" else 3)
        assert summary["assessment"] == training["assessment"]


def test_existing_workspace_is_rejected_without_changing_files(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("previous work")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--scenario", "data", "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "already exists" in completed.stderr
    assert marker.read_text() == "previous work"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.txt"]


def test_walkthrough_copies_only_named_recipe_inputs(tmp_path, monkeypatch):
    import importlib.util
    import shutil

    spec = importlib.util.spec_from_file_location("walkthrough", SCRIPT)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    templates = tmp_path / "templates"
    recipe = templates / "data-only"
    recipe.mkdir(parents=True)
    for name in ("input.csv", "workflow.yaml"):
        shutil.copy2(ROOT / "examples/data-only" / name, recipe / name)
    (recipe / "unrelated.csv").write_text("unrelated user file\n")
    monkeypatch.setattr(example, "EXAMPLES", templates)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = example.run_example("data", workspace)
    assert result["status"] == "succeeded"
    assert not (workspace / "data/unrelated.csv").exists()
    assert (recipe / "unrelated.csv").read_text() == "unrelated user file\n"
