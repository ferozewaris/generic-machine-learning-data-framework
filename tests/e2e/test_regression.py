import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunResult

RECIPE = Path(__file__).parents[2] / "examples/regression"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("refit", [False, True])
def test_regression_public_train_bundle_and_no_fit_inference(tmp_path, refit, engine, monkeypatch):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    for source in RECIPE.iterdir():
        shutil.copy2(source, tmp_path / source.name)
    path = tmp_path / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["ml"]["refit_on_all_data"] = refit
    values["engine"] = engine
    if engine == "polars":
        values["ml"]["input_transfer"] = {
            "enabled": True,
            "source_engine": "polars",
            "target_engine": "pandas",
            "max_rows": 120,
            "max_bytes": 10000,
        }
    path.write_text(yaml.safe_dump(values))
    if refit:
        result = run(path, context=HostContext(run_id="regression", output_dir=tmp_path / "runs"))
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
                "regression",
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
    assert training.pipeline.task == "regression" and not training.pipeline.class_labels
    assert training.evaluated_fit.row_count == 96 and training.predictions.row_count == 24
    assert training.assessment.test_score < 0.1
    assert [record.algorithm for record in result.trials] == [
        "sklearn.dummy_regressor",
        "sklearn.ridge",
        "sklearn.ridge",
    ]
    if refit:
        assert (
            training.refit_fit.row_count == 120
            and training.model == training.refit_model != training.evaluated_model
        )
    else:
        assert training.model == training.evaluated_model and training.refit_model is None
    assert [column.name for column in training.feature_signature] == ["x", "segment"]
    stored = json.loads((tmp_path / "runs/regression/result.json").read_text())
    assert "class_labels" not in stored["training"]["pipeline"]
    assert stored["training"]["assessment"]["test_score"] == training.assessment.test_score
    infer = yaml.safe_load((tmp_path / "inference.yaml").read_text())
    infer["model"]["uri"] = training.model.uri
    (tmp_path / "inference.yaml").write_text(yaml.safe_dump(infer))
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        run(
            tmp_path / "inference.yaml",
            context=HostContext(run_id="denied", output_dir=tmp_path / "runs"),
        )
    assert not (tmp_path / "runs/denied").exists()

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(DummyRegressor, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    inferred = run(
        tmp_path / "inference.yaml",
        context=HostContext(
            run_id="inference",
            output_dir=tmp_path / "runs",
            trusted_artifact_roots=(tmp_path / "runs/regression",),
            allow_pickle=True,
        ),
    )
    assert inferred.status == "succeeded", inferred.errors
    assert inferred.artifacts == [training.model]
    assert inferred.writes[0].row_count == 3
    assert [receipt.output_id for receipt in inferred.writes] == ["predictions"]
    predictions = pd.read_csv(tmp_path / "predictions.csv")
    assert predictions["prediction"].to_list() == pytest.approx([-5.0, -2.0, 1.0], abs=0.05)
    assert predictions.columns.to_list() == ["prediction"]
