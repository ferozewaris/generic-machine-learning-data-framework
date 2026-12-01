"""Fresh standard-pip installations; no system packages or source-tree imports."""

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


def command(args, *, cwd):
    response = subprocess.run(
        [str(arg) for arg in args], cwd=cwd, capture_output=True, text=True, timeout=180
    )
    assert response.returncode == 0, response.stderr
    return response


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    work = tmp_path_factory.mktemp("clean-profile")
    command(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", work], cwd=REPO
    )
    return next(work.glob("*.whl"))


@pytest.fixture(params=["base", "local"])
def installation(request, wheel, tmp_path):
    venv.EnvBuilder(with_pip=True).create(tmp_path / "venv")
    python = tmp_path / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    house = Path(os.environ.get("GMLDF_WHEELHOUSE", REPO / "build/wheelhouse"))
    extra = "[parquet,arima]" if request.param == "local" else ""
    command(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            house,
            "--constraint",
            REPO / "requirements/local.txt",
            str(wheel) + extra,
        ],
        cwd=tmp_path,
    )
    command([python, "-m", "pip", "check"], cwd=tmp_path)
    return request.param, python


def test_clean_pip_profiles_validate_data_train_infer_and_safe_rejections(installation, tmp_path):
    profile, python = installation
    source = tmp_path / "data"
    shutil.copytree(REPO / "examples/data-only", source)
    config = source / "workflow.yaml"
    command([python, "-I", "-m", "gmldf", "validate", "--config", config], cwd=tmp_path)
    isolation = command(
        [
            python,
            "-I",
            "-c",
            "import gmldf, sys; assert not any(n.split('.')[0] in {'pandas', 'numpy', 'statsmodels', 'pyarrow', 'pyspark', 'sklearn', 'mlflow'} for n in sys.modules); print(gmldf.__file__)",
        ],
        cwd=tmp_path,
    )
    assert str(tmp_path / "venv") in isolation.stdout
    run_args = [
        python,
        "-I",
        "-m",
        "gmldf",
        "run",
        "--config",
        config,
        "--run-id",
        "data",
        "--output-dir",
        "runs",
    ]
    if profile == "base":
        rejected = subprocess.run(
            [str(arg) for arg in run_args], cwd=tmp_path, capture_output=True, text=True
        )
        assert rejected.returncode == 2
        error = json.loads(rejected.stderr)["error"]
        assert (
            error["code"] == "CAPABILITY_UNSUPPORTED" and error["dependency"]["package"] == "pandas"
        )
        assert not (source / "runs").exists()
        return
    result = json.loads(command(run_args, cwd=tmp_path).stdout)
    assert result["status"] == "succeeded" and result["writes"][0]["row_count"] == 3
    recipe = tmp_path / "forecasting"
    shutil.copytree(REPO / "examples/forecasting", recipe)
    command(
        [python, "-I", recipe / "generate.py", "--output-dir", recipe / "generated", "--parquet"],
        cwd=tmp_path,
    )
    trained = json.loads(
        command(
            [
                python,
                "-I",
                "-m",
                "gmldf",
                "run",
                "--config",
                recipe / "workflow-parquet.yaml",
                "--run-id",
                "train",
                "--output-dir",
                "runs",
            ],
            cwd=tmp_path,
        ).stdout
    )
    assert trained["status"] == "succeeded"
    assert {trial["algorithm"] for trial in trained["trials"]} == {
        "naive.last",
        "statsmodels.arima",
    }
    infer = recipe / "inference-parquet.yaml"
    values = yaml.safe_load(infer.read_text())
    values["model"]["uri"] = trained["training"]["model"]["uri"]
    infer.write_text(yaml.safe_dump(values))
    args = [
        python,
        "-I",
        "-m",
        "gmldf",
        "run",
        "--config",
        infer,
        "--run-id",
        "infer",
        "--output-dir",
        "runs",
    ]
    rejected = subprocess.run(
        [str(arg) for arg in args], cwd=tmp_path, capture_output=True, text=True
    )
    assert rejected.returncode == 2 and "POLICY_DENIED" in rejected.stderr
    assert not (recipe / "runs/infer").exists()
    inferred = json.loads(
        command(
            [*args, "--trusted-artifact-root", recipe / "runs/train", "--allow-pickle"],
            cwd=tmp_path,
        ).stdout
    )
    assert inferred["status"] == "succeeded" and inferred["writes"][0]["row_count"] == 28
    assert inferred["artifacts"] == [trained["training"]["model"]]
