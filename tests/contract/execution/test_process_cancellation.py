"""Invocation cancellation retains caller ownership and confirms owned-worker exit."""

import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep

import pytest
import yaml

from gmldf import HostContext, run

REPO = Path(__file__).resolve().parents[3]


def recipe(tmp_path):
    shutil.copytree(REPO / "examples/data-only", tmp_path / "recipe")
    return tmp_path / "recipe/workflow.yaml"


@pytest.mark.parametrize("stop", ["cancel", "deadline", "config_timeout"])
def test_public_invocation_stops_before_reading_data_and_preserves_callbacks(tmp_path, stop):
    path = recipe(tmp_path)
    (path.parent / "input.csv").unlink()
    kwargs = {"cancelled": lambda: stop == "cancel"}
    if stop == "deadline":
        kwargs["deadline"] = datetime.now(timezone.utc) - timedelta(seconds=1)
    if stop == "config_timeout":
        values = yaml.safe_load(path.read_text())
        values["execution"]["timeout_seconds"] = 1e-9
        path.write_text(yaml.safe_dump(values))
    result = run(path, context=HostContext(run_id="stop", **kwargs))
    assert result.status == ("cancelled" if stop == "cancel" else "failed")
    assert result.writes == []
    assert not (path.parent / "runs/result.csv").exists()
    if stop != "cancel":
        assert result.errors[0].code == "RESOURCE_LIMIT"
        assert result.errors[0].path == "context.deadline"


def test_cli_signal_handlers_are_scoped_to_the_invocation():
    from gmldf.execution.context import process_cancellation

    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with process_cancellation() as cancelled:
        assert cancelled() is False
        os.kill(os.getpid(), signal.SIGTERM)
        assert cancelled() is True
    assert {sig: signal.getsignal(sig) for sig in original} == original


def test_cli_sigterm_confirms_actual_training_worker_exit_before_cancelled_result(tmp_path):
    root = tmp_path / "forecast"
    shutil.copytree(REPO / "examples/forecasting", root)
    subprocess.run(
        [sys.executable, root / "generate.py", "--output-dir", root / "generated"],
        check=True,
        capture_output=True,
    )
    path = root / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["ml"]["algorithms"] = [
        {"name": "statsmodels.arima", "parameters": {"order": [2, 1, 2], "maxiter": 1000}}
    ]
    path.write_text(yaml.safe_dump(values))
    observer = """
import json, pathlib, sys
import gmldf.automl.workers as workers
launch = workers.subprocess.Popen
pid_file = pathlib.Path(sys.argv.pop(1))
def observe(*args, **kwargs):
    process = launch(*args, **kwargs)
    pid_file.write_text(json.dumps({"pid": process.pid}))
    return process
workers.subprocess.Popen = observe
from gmldf.__main__ import main
raise SystemExit(main(sys.argv[1:]))
"""
    pid_file = tmp_path / "worker.json"
    args = [
        sys.executable,
        "-c",
        observer,
        str(pid_file),
        "run",
        "--config",
        str(path),
        "--run-id",
        "signal",
        "--output-dir",
        "runs",
    ]
    with (tmp_path / "stdout").open("w+") as stdout, (tmp_path / "stderr").open("w+") as stderr:
        process = subprocess.Popen(args, stdout=stdout, stderr=stderr)
        child = None
        try:
            expires = monotonic() + 20
            ledger = root / "runs/signal/events.jsonl"
            while monotonic() < expires and process.poll() is None:
                if ledger.exists() and '"kind":"trial","event":"started"' in ledger.read_text():
                    try:
                        observed = json.loads(pid_file.read_text())["pid"]
                        os.kill(observed, 0)
                    except (FileNotFoundError, ProcessLookupError, json.JSONDecodeError):
                        pass
                    else:
                        child = observed
                        break
                sleep(0.02)
            assert child is not None, "No actual library-owned training worker observed"
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=20) == 130
            with pytest.raises(ProcessLookupError):
                os.kill(child, 0)
            stdout.seek(0)
            result = json.load(stdout)
            assert result["status"] == "cancelled" and result["writes"] == []
            assert json.loads((root / "runs/signal/result.json").read_text()) == result
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            if child is not None:
                try:
                    os.killpg(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_unenforced_memory_limit_rejects_before_any_data_or_run_output(tmp_path):
    from gmldf.core.errors import FrameworkError

    path = recipe(tmp_path)
    values = yaml.safe_load(path.read_text())
    values["execution"]["memory_bytes"] = 1
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(FrameworkError) as caught:
        run(path)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "execution.memory_bytes"
    assert not (path.parent / "runs").exists()


def test_unrepresentable_invocation_timeout_is_a_safe_config_rejection(tmp_path):
    from gmldf.core.config import ConfigError

    path = recipe(tmp_path)
    values = yaml.safe_load(path.read_text())
    values["execution"]["timeout_seconds"] = 1e308
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ConfigError) as caught:
        run(path)
    assert caught.value.path == "execution.timeout_seconds"
    assert not (path.parent / "runs").exists()


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_native_training_preflight_stop_returns_persisted_result_without_ingestion(tmp_path, stop):
    root = tmp_path / "forecast"
    shutil.copytree(REPO / "examples/forecasting", root)
    path = root / "workflow.yaml"
    values = yaml.safe_load(path.read_text())
    values["ml"]["algorithms"] = [{"name": "naive.last"}]
    path.write_text(yaml.safe_dump(values))
    host = HostContext(
        run_id="preflight",
        cancelled=lambda: stop == "cancel",
        deadline=datetime.now(timezone.utc) - timedelta(seconds=1) if stop == "deadline" else None,
    )
    result = run(path, context=host)
    assert result.status == ("cancelled" if stop == "cancel" else "failed")
    assert [s.stage_id for s in result.stages] == ["preflight"]
    assert result.writes == [] and result.trials == [] and result.artifacts == []
    assert json.loads((root / "runs/preflight/result.json").read_text()) == result.model_dump(
        mode="json"
    )
