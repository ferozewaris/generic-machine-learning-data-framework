import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.types import RunResult


@pytest.mark.parametrize("refit", [False, True])
def test_prophet_public_training_json_and_no_fit_inference(tmp_path, refit, monkeypatch):
    from prophet import Prophet

    recipe = Path(__file__).parents[2] / "examples/forecasting"
    for source in recipe.iterdir():
        if source.is_file():
            shutil.copy2(source, tmp_path / source.name)
    generated = subprocess.run(
        [sys.executable, str(recipe / "generate.py"), "--output-dir", str(tmp_path / "generated")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert generated.returncode == 0, generated.stderr
    path = tmp_path / "workflow.yaml"
    config = yaml.safe_load(path.read_text())
    config["ml"]["algorithms"] = [
        {
            "name": "prophet",
            "parameters": {"n_changepoints": 5},
            "search_space": {"changepoint_prior_scale": [0.01, 0.1]},
        }
    ]
    config["ml"]["tuning"]["max_trials"] = 2
    config["ml"]["refit_on_all_data"] = refit
    path.write_text(yaml.safe_dump(config))
    if refit:
        result = run(path, context=HostContext(run_id="prophet", output_dir=tmp_path / "runs"))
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
                "prophet",
                "--output-dir",
                str(tmp_path / "runs"),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert response.returncode == 0, response.stderr
        result = RunResult.model_validate_json(response.stdout)
    assert result.status == "succeeded", result.errors
    training = result.training
    assert len(result.trials) == 2 and all(t.algorithm == "prophet" for t in result.trials)
    assert training.pipeline.format == "gmldf.prophet.json.v1"
    assert training.assessment.test_score >= 0 and training.predictions.row_count == 28
    if refit:
        assert training.refit_model == training.model != training.evaluated_model
    dates = pd.date_range(
        training.refit_fit.cutoff if refit else training.evaluated_fit.cutoff, periods=4, freq="D"
    )[1:]
    pd.DataFrame({"date": dates.strftime("%Y-%m-%dT%H:%M:%SZ")}).to_csv(
        tmp_path / "features.csv", index=False
    )
    infer_path = tmp_path / "inference.yaml"
    infer = yaml.safe_load(infer_path.read_text())
    infer["model"]["uri"] = training.model.uri
    infer["sources"][0]["location"] = "features.csv"
    infer["sources"][0]["options"]["date_formats"]["date"] = "%Y-%m-%dT%H:%M:%SZ"
    infer_path.write_text(yaml.safe_dump(infer))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    inferred = run(
        infer_path,
        context=HostContext(
            run_id="inference",
            output_dir=tmp_path / "runs",
            trusted_artifact_roots=(tmp_path / "runs/prophet",),
        ),
    )
    assert inferred.status == "succeeded", inferred.errors
    assert inferred.artifacts == [training.model] and inferred.writes[0].row_count == 3
    predictions = pd.read_csv(tmp_path / "future-predictions.csv")
    assert pd.to_datetime(predictions.timestamp, utc=True).to_list() == dates.to_list()
    assert predictions.prediction.notna().all()
