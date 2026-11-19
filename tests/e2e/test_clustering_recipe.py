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
from gmldf.core.types import DatasetRef, RunContext, RunResult
from gmldf.model_lifecycle import local

RECIPE = Path(__file__).parents[2] / "examples/clustering"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("refit", [False, True])
def test_clustering_public_train_and_no_fit_inference_preserve_row_identity(
    tmp_path, engine, refit, monkeypatch
):
    from sklearn.cluster import KMeans
    from sklearn.pipeline import Pipeline

    for source in RECIPE.iterdir():
        shutil.copy2(source, tmp_path / source.name)
    path = tmp_path / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["engine"] = engine
    values["ml"]["refit_on_all_data"] = refit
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
        result = run(path, context=HostContext(run_id="clustering", output_dir=tmp_path / "runs"))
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
                "clustering",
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
    assert (
        training.pipeline.task == "clustering"
        and training.assessment.protocol == "holdout_internal"
    )
    assert training.assessment.row_count == 24 and training.assessment.test_score is None
    assert training.assessment.validation_score > 0.9 and training.evaluated_fit.row_count == 96
    assert training.assessment_fit_count == 0 and len(result.trials) == 2
    assert all(c.algorithm == "sklearn.kmeans" for c in result.trials)
    if refit:
        assert (
            training.refit_fit.row_count == 120
            and training.model == training.refit_model != training.evaluated_model
        )
    else:
        assert training.model == training.evaluated_model and training.refit_model is None
    original = pd.read_csv(tmp_path / "input.csv")
    assignments = pd.read_csv(tmp_path / "assignments.csv")
    assert assignments["record_id"].to_list() == original["record_id"].to_list()
    assert assignments["cluster"].nunique() == 2
    assert (
        pd.read_csv(tmp_path / "native-rows.csv")["record_id"].to_list()
        == original["record_id"].to_list()
    )
    assert {receipt.output_id for receipt in result.writes} == {"native", "assignments"}
    stored = json.loads((tmp_path / "runs/clustering/result.json").read_text())
    assert stored["training"]["assessment"]["protocol"] == "holdout_internal"
    assert stored["training"]["assessment"]["test_score"] is None
    infer = yaml.safe_load((tmp_path / "inference.yaml").read_text())
    infer["model"]["uri"] = training.model.uri
    (tmp_path / "inference.yaml").write_text(yaml.safe_dump(infer))
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        run(
            tmp_path / "inference.yaml",
            context=HostContext(run_id="denied", output_dir=tmp_path / "runs"),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    context = RunContext(
        identity=result.identity,
        artifact_root=(tmp_path / "runs/clustering").as_uri(),
        trusted_artifact_roots=[(tmp_path / "runs/clustering").as_uri()],
        allowed_capabilities=[c.id for c in local.capabilities] + ["local_pickle_load"],
    )
    evaluated = local.load(training.evaluated_model, context)
    source = DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        columns=training.feature_signature,
        row_count=120,
    ).with_handle(original)
    assert evaluated.predict(source).predictions.handle.to_dict("list") == assignments.to_dict(
        "list"
    )
    inferred = run(
        tmp_path / "inference.yaml",
        context=HostContext(
            run_id="inference",
            output_dir=tmp_path / "runs",
            trusted_artifact_roots=(tmp_path / "runs/clustering",),
            allow_pickle=True,
        ),
    )
    assert inferred.status == "succeeded", inferred.errors
    assert inferred.artifacts == [training.model] and inferred.writes[0].row_count == 3
    predicted = pd.read_csv(tmp_path / "predictions.csv")
    assert predicted["record_id"].to_list() == [9001, 9003, 9002]
    assert (
        predicted["cluster"].iloc[0] == predicted["cluster"].iloc[2] != predicted["cluster"].iloc[1]
    )
