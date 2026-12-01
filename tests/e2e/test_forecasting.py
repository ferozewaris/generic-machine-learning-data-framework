"""Runnable generic recipes: formats, independent evidence, and artifact-specific origins."""

import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from gmldf.core.types import RunContext
from gmldf.execution.local import run_local
from gmldf.model_lifecycle.local import read_bundle

RECIPE = Path(__file__).parents[2] / "examples/forecasting"


@pytest.mark.parametrize("refit", [False, True])
def test_forecasting_recipes_match_formats_and_preserve_recomputable_evidence(tmp_path, refit):
    variants = []
    for format in ("csv", "parquet"):
        folder = tmp_path / format
        folder.mkdir()
        for path in RECIPE.glob("*.yaml"):
            shutil.copy2(path, folder / path.name)
        generated = subprocess.run(
            [
                sys.executable,
                str(RECIPE / "generate.py"),
                "--output-dir",
                str(folder / "generated"),
                "--parquet",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert generated.returncode == 0, generated.stderr
        training_path = folder / ("workflow.yaml" if format == "csv" else "workflow-parquet.yaml")
        values = yaml.safe_load(training_path.read_text())
        values["ml"]["refit_on_all_data"] = refit
        training_path.write_text(yaml.safe_dump(values))
        result = run_local(training_path, run_id="forecast", output_dir=Path("runs"))
        assert result.status == "succeeded", result.errors
        training = result.training
        assert training.assessment.metric == "mae"
        assert training.assessment.greater_is_better is False
        assert training.evaluated_fit.row_count == 703
        assert training.evaluated_fit.cutoff == pd.Timestamp("2024-12-03", tz="UTC")
        assert len(training.candidates) == 3
        assert [trial.algorithm for trial in training.candidates] == [
            "naive.last",
            "statsmodels.arima",
            "statsmodels.arima",
        ]
        assert all(trial.status == "succeeded" for trial in training.candidates)
        assert [domain.defaults_version for domain in training.resolved_search] == [
            "naive.last.v1",
            "statsmodels.arima.v1",
        ]
        leaderboard = sorted(training.candidates, key=lambda trial: trial.validation_score)
        assert training.pipeline.selected_trial_id == leaderboard[0].trial_id
        source = pd.read_csv(folder / "generated/input.csv")
        assert len(source) == 731
        baseline_mae = statistics.mean(
            abs(float(target) - float(source["value"].iloc[674]))
            for target in source["value"].iloc[675:703]
        )
        assert training.candidates[0].validation_score == pytest.approx(baseline_mae, abs=1e-12)
        prediction_path = folder / (
            "test-predictions.csv" if format == "csv" else "test-predictions.parquet"
        )
        predictions = (
            pd.read_csv(prediction_path) if format == "csv" else pd.read_parquet(prediction_path)
        )
        dates = pd.to_datetime(predictions["timestamp"], utc=True)
        assert dates.to_list() == pd.date_range("2024-12-04", periods=28, tz="UTC").to_list()
        actual_mae = statistics.mean(
            abs(float(target) - float(prediction))
            for target, prediction in zip(
                source["value"].iloc[703:], predictions["prediction"], strict=True
            )
        )
        assert training.assessment.test_score == pytest.approx(actual_mae, abs=1e-12)
        root = folder / "runs/forecast"
        assert (
            json.loads((root / "result.json").read_text())["training"]["assessment"]["test_score"]
            == training.assessment.test_score
        )
        context = RunContext(
            identity=result.identity,
            artifact_root=root.as_uri(),
            trusted_artifact_roots=[root.as_uri()],
            allowed_capabilities=["local_model_bundle_load"],
        )
        manifest = read_bundle(training.model, context)
        assert manifest.training_result.assessment.test_score == training.assessment.test_score
        assert manifest.training_result.candidates == training.candidates
        assert manifest.training_result.pipeline.selected_trial_id == leaderboard[0].trial_id
        assert training.assessment.model == training.evaluated_model
        fit = training.refit_fit if refit else training.evaluated_fit
        if refit:
            assert training.refit_model == training.model != training.evaluated_model
            assert fit.row_count == 731 and fit.cutoff == pd.Timestamp("2024-12-31", tz="UTC")
        else:
            assert training.model == training.evaluated_model and training.refit_model is None
        inference_path = folder / (
            "inference.yaml" if format == "csv" else "inference-parquet.yaml"
        )
        inference_values = yaml.safe_load(inference_path.read_text())
        inference_values["model"]["uri"] = training.model.uri
        if refit:
            inference_values["sources"][0]["location"] = f"generated/future-refit.{format}"
        inference_path.write_text(yaml.safe_dump(inference_values))
        inferred = run_local(
            inference_path,
            run_id="future",
            output_dir=Path("runs"),
            trusted_artifact_roots=[root],
            allow_pickle=True,
        )
        assert inferred.status == "succeeded", inferred.errors
        assert inferred.artifacts == [training.model]
        future_path = folder / (
            "future-predictions.csv" if format == "csv" else "future-predictions.parquet"
        )
        future = pd.read_csv(future_path) if format == "csv" else pd.read_parquet(future_path)
        expected_dates = pd.date_range(fit.cutoff + pd.Timedelta(days=1), periods=28)
        assert pd.to_datetime(future["timestamp"], utc=True).to_list() == expected_dates.to_list()
        variants.append((training, predictions, future))
    left, right = variants
    assert [trial.validation_score for trial in left[0].candidates] == pytest.approx(
        [trial.validation_score for trial in right[0].candidates], rel=1e-6, abs=1e-6
    )
    assert left[0].assessment.test_score == pytest.approx(
        right[0].assessment.test_score, rel=1e-6, abs=1e-6
    )
    assert left[1]["prediction"].to_list() == pytest.approx(
        right[1]["prediction"].to_list(), rel=1e-6, abs=1e-6
    )
    assert left[2]["prediction"].to_list() == pytest.approx(
        right[2]["prediction"].to_list(), rel=1e-6, abs=1e-6
    )


def test_fixture_generator_csv_mode_has_no_optional_backend_imports(tmp_path):
    script = """
import importlib.abc, runpy, sys
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pyarrow','pandas','numpy'}:
            raise RuntimeError('CSV fixture generation imported an optional backend')
sys.meta_path.insert(0, Blocker())
path, output = sys.argv[1:]
sys.argv = [path, '--output-dir', output]
runpy.run_path(path, run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(RECIPE / "generate.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "future-evaluated.csv",
        "future-refit.csv",
        "input.csv",
    ]


def test_fixture_generator_never_replaces_existing_inputs(tmp_path):
    command = [
        sys.executable,
        str(RECIPE / "generate.py"),
        "--output-dir",
        str(tmp_path),
        "--parquet",
    ]
    first = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stderr
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    second = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert second.returncode != 0
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
