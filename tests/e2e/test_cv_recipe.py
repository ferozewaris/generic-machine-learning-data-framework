import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.types import RunResult


@pytest.mark.parametrize("protocol", ["group_kfold", "temporal_cv"])
def test_public_cv_config_trains_and_serializes_fold_evidence(tmp_path, protocol):
    values = yaml.safe_load(
        (Path(__file__).parents[2] / "examples/regression/workflow.yaml").read_text()
    )
    x = np.linspace(-2, 2, 120)
    pd.DataFrame(
        {
            "x": x,
            "segment": ["a", "b"] * 60,
            "value": x * 3 - 2,
            "entity": np.repeat(np.arange(20), 6),
            "time": pd.date_range("2024-01-01", periods=60, tz="UTC").repeat(2),
        }
    ).to_csv(tmp_path / "input.csv", index=False)
    values["sources"][0]["columns"].update(entity="int64", time="timestamp")
    values["sources"][0]["options"].update(date_formats={"time": "%Y-%m-%d %H:%M:%S%z"}, utc=True)
    values["ml"]["algorithms"] = [{"name": "sklearn.ridge"}]
    values["ml"]["tuning"]["max_trials"] = 1
    if protocol == "group_kfold":
        values["ml"]["group_columns"] = ["entity"]
        values["ml"]["split"] = {
            "method": protocol,
            "n_splits": 3,
            "test_fraction": 0.2,
            "seed": 42,
        }
    else:
        values["ml"]["time_column"] = "time"
        values["ml"]["split"] = {
            "method": protocol,
            "n_splits": 3,
            "validation_steps": 5,
            "gap_steps": 2,
            "test_start": "2024-02-20T00:00:00Z",
            "test_end": "2024-02-29T00:00:00Z",
        }
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(values))
    if protocol == "group_kfold":
        result = run(path, context=HostContext(run_id="cv", output_dir=tmp_path / "runs"))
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
                "cv",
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
    assert result.training.assessment.protocol == protocol
    assert result.trials[0].fit_count == 3 and len(result.trials[0].fold_scores) == 3
    persisted = json.loads((tmp_path / "runs/cv/result.json").read_text())
    assert len(persisted["training"]["candidates"][0]["fold_scores"]) == 3
    assert (
        pd.read_csv(tmp_path / "test-predictions.csv").shape[0]
        == result.training.assessment.row_count
    )
