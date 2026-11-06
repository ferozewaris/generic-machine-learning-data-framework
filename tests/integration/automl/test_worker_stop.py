import json
import math
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from gmldf.automl import workers
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity

pytestmark = pytest.mark.integration


def context(**updates):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        **updates,
    )


def test_real_worker_returns_values_and_is_reaped():
    budget = workers.TrainingBudget(context(), 30.0)
    workers.require_worker_support(budget)
    pid = workers.run_in_worker(os.getpid, budget=budget)
    assert pid != os.getpid()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert workers.run_in_worker(math.fsum, [1.0, 2.0], budget=budget) == 3.0


@pytest.mark.parametrize(
    "reason,ignore_term", [("deadline", False), ("cancelled", False), ("deadline", True)]
)
def test_running_worker_is_stopped_and_reaped_before_stop_is_reported(
    tmp_path, reason, ignore_term
):
    marker = tmp_path / "ready.json"
    started = time.monotonic()

    def clock():
        return 31.0 if marker.exists() or time.monotonic() - started > 10 else 0.0

    def cancelled():
        return marker.exists() if reason == "cancelled" else False

    budget = workers.TrainingBudget(context(cancelled=cancelled), 30.0, clock=clock)
    code = f"""
import os, signal, time, json
from pathlib import Path
if {ignore_term!r}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
marker = Path({str(marker)!r})
payload = {{'pid':os.getpid(), 'root_mode':Path.cwd().stat().st_mode & 0o777,
            'file_modes':[p.stat().st_mode & 0o777 for p in Path.cwd().iterdir() if p.is_file()]}}
ready = marker.with_suffix('.pending')
ready.write_text(json.dumps(payload))
ready.replace(marker)
time.sleep(30)
"""
    with pytest.raises(workers.TrainingStopped) as caught:
        workers.run_in_worker(exec, code, budget=budget)
    assert caught.value.reason == reason
    evidence = json.loads(marker.read_text())
    assert evidence["root_mode"] == 0o700
    assert evidence["file_modes"] == [0o600]
    assert caught.value.worker_pid == evidence["pid"]
    assert caught.value.worker_exitcode < 0
    if ignore_term:
        assert caught.value.worker_exitcode == -signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        os.kill(evidence["pid"], 0)


def test_expired_budget_starts_no_process_or_function(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("process started after expiry")

    monkeypatch.setattr(workers.subprocess, "Popen", unexpected)
    budget = workers.TrainingBudget(
        context(deadline=datetime(2000, 1, 1, tzinfo=timezone.utc)), 30.0
    )
    with pytest.raises(workers.TrainingStopped):
        workers.run_in_worker(os.getpid, budget=budget)
    assert list(tmp_path.iterdir()) == []


def test_private_ipc_is_cleaned_after_success_and_safe_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(workers.tempfile, "tempdir", str(tmp_path))
    budget = workers.TrainingBudget(context(), 30.0)
    assert workers.run_in_worker(math.fsum, [1.0, 2.0], budget=budget) == 3.0
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(FrameworkError) as caught:
        workers.run_in_worker(int, "secret-input-invalid-number", budget=budget)
    assert caught.value.error.code == "EXECUTION_FAILED"
    assert "secret-input-invalid-number" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_abrupt_child_exit_is_safe_execution_failure():
    with pytest.raises(FrameworkError) as caught:
        workers.run_in_worker(os._exit, 7, budget=workers.TrainingBudget(context(), 30.0))
    assert caught.value.error.code == "EXECUTION_FAILED"


def test_unsupported_process_mode_rejects_before_launch(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported process launched")

    monkeypatch.setattr(workers, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(workers.subprocess, "Popen", unexpected)
    with pytest.raises(FrameworkError) as caught:
        workers.require_worker_support(workers.TrainingBudget(context(), 30.0))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_actual_arima_fitted_handle_survives_private_worker_transfer():
    from gmldf.automl.candidates.arima import fit_arima

    frame = pd.read_csv(Path(__file__).parents[2] / "fixtures/automl/sales.csv").iloc[:675]
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    model = workers.run_in_worker(
        fit_arima,
        frame,
        time_column="date",
        target="value",
        frequency="D",
        parameters={"order": [1, 1, 0], "trend": "t"},
        budget=workers.TrainingBudget(context(), 30.0),
    )
    assert model.results.nobs == 675
    predictions = model.forecast(2)
    assert (
        predictions["timestamp"].tolist()
        == pd.date_range("2024-11-06", periods=2, tz="UTC").tolist()
    )
    assert predictions["prediction"].map(math.isfinite).all()


@pytest.mark.parametrize("mode", ["deadline", "normal", "abrupt"])
def test_owned_descendant_is_stopped_even_after_worker_leader_exits(tmp_path, mode):
    marker = tmp_path / "descendant.json"
    started = time.monotonic()

    def clock():
        expired = (mode == "deadline" and marker.exists()) or time.monotonic() - started > 10
        return 31.0 if expired else 0.0

    child_code = f"""
import os, signal, time, json
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
marker = Path({str(marker)!r})
ready = marker.with_suffix('.pending')
ready.write_text(json.dumps({{'pid':os.getpid(),'leader':os.getppid()}}))
ready.replace(marker)
time.sleep(30)
"""
    code = f"""
import os, sys, time, subprocess
from pathlib import Path
child = subprocess.Popen([sys.executable,'-I','-c',{child_code!r}])
while not Path({str(marker)!r}).exists():
    time.sleep(0.01)
if {mode!r} == 'abrupt':
    os._exit(7)
if {mode!r} == 'deadline':
    time.sleep(30)
"""
    try:
        budget = workers.TrainingBudget(context(), 30.0, clock=clock)
        if mode == "deadline":
            with pytest.raises(workers.TrainingStopped):
                workers.run_in_worker(exec, code, budget=budget)
        elif mode == "abrupt":
            with pytest.raises(FrameworkError) as caught:
                workers.run_in_worker(exec, code, budget=budget)
            assert caught.value.error.code == "EXECUTION_FAILED"
        else:
            assert workers.run_in_worker(exec, code, budget=budget) is None
        evidence = json.loads(marker.read_text())
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                os.kill(evidence["pid"], 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        with pytest.raises(ProcessLookupError):
            os.kill(evidence["pid"], 0)
    finally:
        if marker.exists():
            try:
                os.killpg(json.loads(marker.read_text())["leader"], signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_native_worker_output_cannot_leak_into_public_streams(capfd):
    code = "import sys; print('secret-worker-value'); print('secret-worker-value',file=sys.stderr)"
    assert workers.run_in_worker(exec, code, budget=workers.TrainingBudget(context(), 30.0)) is None
    captured = capfd.readouterr()
    assert captured.out == captured.err == ""


def test_unserializable_job_rejects_before_process_creation(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported job process started")

    monkeypatch.setattr(workers.subprocess, "Popen", unexpected)
    with pytest.raises(FrameworkError) as caught:
        workers.run_in_worker(lambda: 1, budget=workers.TrainingBudget(context(), 30.0))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_monitor_callback_failure_stops_running_worker_before_fatal_error(tmp_path):
    marker = tmp_path / "callback-worker.json"

    def cancelled():
        if marker.exists():
            raise ValueError("secret-callback-state")
        return False

    code = f"""
import os, time
from pathlib import Path
marker = Path({str(marker)!r})
ready = marker.with_suffix('.pending')
ready.write_text(str(os.getpid()))
ready.replace(marker)
time.sleep(30)
"""
    with pytest.raises(FrameworkError) as caught:
        workers.run_in_worker(
            exec, code, budget=workers.TrainingBudget(context(cancelled=cancelled), 10.0)
        )
    assert caught.value.error.code == "EXECUTION_FAILED"
    assert "secret-callback-state" not in str(caught.value)
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
