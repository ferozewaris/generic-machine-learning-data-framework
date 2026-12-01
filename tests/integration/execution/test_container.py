"""Explicit local-daemon acceptance; never publish an image or manage remote jobs."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[3]


def test_user_launched_container_runs_the_installed_library_with_durable_outputs(tmp_path):
    docker = (
        os.environ.get("GMLDF_DOCKER")
        or shutil.which("docker")
        or str(Path.home() / ".docker/bin/docker")
    )

    def invoke(*args, timeout=60):
        response = subprocess.run(
            [docker, *args], cwd=REPO, capture_output=True, text=True, timeout=timeout
        )
        assert response.returncode == 0, response.stderr
        return response.stdout

    invoke("info", "--format", "{{.ServerVersion}}")
    image = "gmldf-test:" + uuid4().hex
    try:
        invoke(
            "build",
            "--tag",
            image,
            "--file",
            "examples/environments/container/Dockerfile",
            ".",
            timeout=900,
        )
        source = tmp_path / "recipe"
        shutil.copytree(REPO / "examples/data-only", source)
        outputs = source / "runs"
        outputs.mkdir(mode=0o777)
        outputs.chmod(0o777)
        result = json.loads(
            invoke(
                "run",
                "--rm",
                "--read-only",
                "--network",
                "none",
                "--tmpfs",
                "/tmp",
                "--mount",
                f"type=bind,source={source},target=/work,readonly",
                "--mount",
                f"type=bind,source={outputs},target=/work/runs",
                image,
                "run",
                "--config",
                "/work/workflow.yaml",
                "--run-id",
                "container",
                "--output-dir",
                "runs",
            )
        )
        assert result["status"] == "succeeded"
        assert result["writes"][0]["row_count"] == 3
        assert (outputs / "result.csv").read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"
        assert json.loads((outputs / "container/result.json").read_text()) == result
        identity = json.loads(invoke("image", "inspect", image))[0]
        (tmp_path / "image-evidence.json").write_text(
            json.dumps(
                {
                    "image_id": identity["Id"],
                    "architecture": identity["Architecture"],
                    "os": identity["Os"],
                    "runtime": result["identity"],
                }
            )
        )
    finally:
        subprocess.run([docker, "image", "rm", image], capture_output=True, text=True, timeout=60)
