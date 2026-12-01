import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.types import RunResult


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("refit", [False, True])
def test_xgboost_public_config_training_and_no_fit_inference(tmp_path, task, refit, monkeypatch):
    from sklearn.pipeline import Pipeline

    from gmldf.automl.candidates.xgboost import native_xgboost

    recipe = Path(__file__).parents[2] / "examples" / task
    for source in recipe.iterdir():
        shutil.copy2(source, tmp_path / source.name)
    path = tmp_path / "workflow.yaml"
    config = yaml.safe_load(path.read_text())
    variant = "classifier" if task == "classification" else "regressor"
    config["ml"]["algorithms"] = [
        {
            "name": f"xgboost.{variant}",
            "parameters": {"n_estimators": 30, "max_depth": 3},
            "search_space": {"learning_rate": [0.1, 0.2]},
        }
    ]
    config["ml"]["tuning"]["max_trials"] = 2
    config["ml"]["refit_on_all_data"] = refit
    path.write_text(yaml.safe_dump(config))
    if refit:
        result = run(path, context=HostContext(run_id="xgboost", output_dir=tmp_path / "runs"))
    else:
        response = subprocess.run(
            [
                sys.executable,
                "-m",
                "gmldf",
                "run",
                "--config",
                str(path),
                "--run-id",
                "xgboost",
                "--output-dir",
                str(tmp_path / "runs"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert response.returncode == 0, response.stderr
        result = RunResult.model_validate_json(response.stdout)
    assert result.status == "succeeded", result.errors
    training = result.training
    assert len(result.trials) == 2 and all(
        t.algorithm == f"xgboost.{variant}" for t in result.trials
    )
    assert training.evaluated_fit.row_count == 96 and training.predictions.row_count == 24
    assert training.pipeline.format == f"gmldf.xgboost.{variant}.pickle.v1"
    assert (
        training.assessment.test_score >= 0.9
        if task == "classification"
        else training.assessment.test_score < 0.5
    )
    if refit:
        assert training.refit_model == training.model != training.evaluated_model
    infer_path = tmp_path / "inference.yaml"
    infer = yaml.safe_load(infer_path.read_text())
    infer["model"]["uri"] = training.model.uri
    infer_path.write_text(yaml.safe_dump(infer))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(native_xgboost(), "train", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    inferred = run(
        infer_path,
        context=HostContext(
            run_id="inference",
            output_dir=tmp_path / "runs",
            trusted_artifact_roots=(tmp_path / "runs/xgboost",),
            allow_pickle=True,
        ),
    )
    assert inferred.status == "succeeded", inferred.errors
    assert inferred.artifacts == [training.model] and inferred.writes[0].row_count == 3
    predictions = pd.read_csv(tmp_path / "predictions.csv")
    if task == "classification":
        assert (
            predictions["prediction"].iloc[0] == "no" and predictions["prediction"].iloc[2] == "yes"
        )
        assert predictions[["probability_0", "probability_1"]].sum(
            axis=1
        ).to_list() == pytest.approx([1.0] * 3)
    else:
        assert predictions["prediction"].to_list() == pytest.approx([-5.0, -2.0, 1.0], abs=0.5)
