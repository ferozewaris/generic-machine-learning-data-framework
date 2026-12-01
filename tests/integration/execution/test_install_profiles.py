"""Independent offline standard-pip installs of the recorded target-specific resolutions."""

import json
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
INDEX = json.loads((ROOT / "requirements/compatibility-index.json").read_text())
SELECTED = os.environ.get("GMLDF_INSTALL_PROFILES", "").split(",")
PROFILES = [name for name in INDEX["profiles"] if not any(SELECTED) or name in SELECTED]


def command(args, *, cwd, env=None):
    result = subprocess.run(
        [str(arg) for arg in args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("name", PROFILES)
def test_independent_pinned_installation(name, tmp_path):
    expected = INDEX["target"]
    assert (
        platform.python_version() == expected["python"]
        and sys.platform == expected["sys_platform"]
        and platform.machine() == expected["machine"]
    )
    profile = INDEX["profiles"][name]
    lock = ROOT / profile["lock"]
    assert lock.is_file(), "Generate the actual target resolution before claiming profile evidence"
    wheel = Path(
        os.environ.get("GMLDF_INSTALL_WHEEL", ROOT / "dist/gmldf-0.1.0a1-py3-none-any.whl")
    )
    assert wheel.is_file(), "Build the current wheel before installing"
    house = Path(os.environ.get("GMLDF_WHEELHOUSE", ROOT / "build/wheelhouse"))
    venv.EnvBuilder(with_pip=True).create(tmp_path / "venv")
    python = tmp_path / "venv/bin/python"
    extra = "[" + ",".join(profile["extras"]) + "]" if profile["extras"] else ""
    command(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            house,
            "-r",
            lock,
            str(wheel) + extra,
        ],
        cwd=tmp_path,
    )
    command([python, "-m", "pip", "check"], cwd=tmp_path)
    env = os.environ.copy()
    for variable in ("PYTHONPATH", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env.pop(variable, None)
    if name == "xgboost":
        purelib = command(
            [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            cwd=tmp_path,
        ).strip()
        libraries = Path(purelib) / "sklearn/.dylibs"
        assert libraries.is_dir(), (
            "This recorded macOS XGBoost profile requires its tested OpenMP runtime"
        )
        env["DYLD_LIBRARY_PATH"] = str(libraries)
    probe = ROOT / "tests/integration/execution/install_profile_probe.py"
    output = command([python, "-I", probe, json.dumps(profile)], cwd=tmp_path, env=env)
    evidence = json.loads(output)
    assert str(tmp_path / "venv") in evidence["gmldf_path"]
    for line in lock.read_text().splitlines():
        if line and not line.startswith("#"):
            package, version = line.split("==", 1)
            assert evidence["versions"][package] == version
    (tmp_path / "installation.json").write_text(json.dumps(evidence, sort_keys=True))
    if name == "base":
        command(
            [
                python,
                "-I",
                "-m",
                "gmldf",
                "validate",
                "--config",
                ROOT / "examples/data-only/workflow.yaml",
            ],
            cwd=tmp_path,
        )
        rejected = subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "gmldf",
                "run",
                "--config",
                str(ROOT / "examples/data-only/workflow.yaml"),
                "--run-id",
                "missing",
                "--output-dir",
                str(tmp_path / "runs"),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert rejected.returncode == 2
        assert json.loads(rejected.stderr)["error"]["dependency"]["package"] == "pandas"
        assert not (tmp_path / "runs").exists()
