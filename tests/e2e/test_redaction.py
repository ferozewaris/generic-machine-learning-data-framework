import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SENTINEL = "https://user:SENTINEL@host/path?token=SENTINEL"


@pytest.mark.parametrize("surface", ["argument", "config_key"])
def test_cli_rejects_without_echoing_secret_input(tmp_path, surface):
    path = tmp_path / "config.yaml"
    config = yaml.safe_load((REPO / "examples/data-only/workflow.yaml").read_text())
    config[SENTINEL] = "value"
    path.write_text(yaml.safe_dump(config))
    args = [SENTINEL] if surface == "argument" else ["validate", "--config", str(path)]
    response = subprocess.run(
        [sys.executable, "-m", "gmldf", *args], capture_output=True, text=True
    )
    assert response.returncode == 2
    assert "SENTINEL" not in response.stdout + response.stderr
    assert "Traceback" not in response.stderr


def test_cli_persists_exact_correlated_events_without_raw_records(tmp_path):
    shutil.copytree(REPO / "examples/data-only", tmp_path / "recipe")
    response = subprocess.run(
        [
            sys.executable,
            "-m",
            "gmldf",
            "run",
            "--config",
            str(tmp_path / "recipe/workflow.yaml"),
            "--run-id",
            "events",
            "--output-dir",
            "runs",
        ],
        capture_output=True,
        text=True,
    )
    assert response.returncode == 0, response.stderr
    result = json.loads(response.stdout)
    events = [json.loads(line) for line in response.stderr.splitlines()]
    ledger = tmp_path / "recipe/runs/events/events.jsonl"
    assert [json.loads(line) for line in ledger.read_text().splitlines()] == events
    assert [e["event"] for e in events if e["kind"] == "run"] == ["started", "succeeded"]
    assert all(e["identity"] == result["identity"] and e["entry_point"] == "cli" for e in events)
    assert all("raw_records" not in e and "handle" not in e for e in events)
