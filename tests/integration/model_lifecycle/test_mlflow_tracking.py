import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import CandidateRecord, RunIdentity, RunResult

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tracking_server(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    with (root / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--backend-store-uri",
                f"sqlite:///{root / 'tracking.db'}",
                "--artifacts-destination",
                str(root / "artifacts"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"tracking server exited; see {root / 'server.log'}")
                try:
                    with urllib.request.urlopen(uri + "/health", timeout=0.5) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                pytest.fail("tracking server did not become ready")
            yield uri
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def result():
    now = datetime.now(timezone.utc)
    return RunResult(
        identity=RunIdentity(
            run_id="tracked",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        status="succeeded",
        reason="completed",
        started_at=now,
        finished_at=now,
        trials=[
            CandidateRecord(
                trial_id="trial_0",
                algorithm="sklearn.ridge",
                parameters={"alpha": 1.0},
                status="succeeded",
                validation_score=0.25,
                fit_count=3,
            ),
            CandidateRecord(
                trial_id="trial_1",
                algorithm="sklearn.ridge",
                parameters={"alpha": 2.0},
                status="failed",
                error={"code": "EXECUTION_FAILED"},
                fit_count=1,
            ),
        ],
    )


def test_real_tracking_server_receives_parent_trials_direction_and_report(
    tracking_server, tmp_path
):
    from mlflow import MlflowClient

    from gmldf.model_lifecycle.mlflow_tracking import MLflowTracker, TrackingSpec

    spec = TrackingSpec(uri=tracking_server, experiment="comparison", mode="required")
    report = MLflowTracker(spec).track(result(), metric="mae")
    assert report.status == "succeeded" and report.parent_run_id
    client = MlflowClient(tracking_uri=tracking_server)
    parent = client.get_run(report.parent_run_id)
    assert parent.info.status == "FINISHED"
    assert parent.data.tags["gmldf.metric"] == "mae"
    assert parent.data.tags["gmldf.greater_is_better"] == "false"
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{report.parent_run_id}'",
    )
    assert len(children) == 2
    children = {r.data.tags["gmldf.trial_id"]: r for r in children}
    assert children["trial_0"].data.params["alpha"] == "1.0"
    assert children["trial_0"].data.metrics["validation_score"] == 0.25
    assert children["trial_0"].data.metrics["fit_count"] == 3
    assert children["trial_1"].info.status == "FAILED"
    manifest = client.download_artifacts(report.parent_run_id, "result.json", str(tmp_path))
    assert json.loads(open(manifest).read())["identity"]["code_version"] == "test"


@pytest.mark.parametrize("mode", ["required", "best_effort"])
def test_tracking_outage_has_explicit_policy_and_redacted_diagnostics(mode):
    from gmldf.model_lifecycle.mlflow_tracking import MLflowTracker, TrackingSpec

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        uri = f"http://127.0.0.1:{sock.getsockname()[1]}"
    tracker = MLflowTracker(TrackingSpec(uri=uri, experiment="outage", mode=mode))
    if mode == "required":
        with pytest.raises(FrameworkError, match="EXECUTION_FAILED") as caught:
            tracker.track(result(), metric="mae")
        assert caught.value.error.path == "tracking"
    else:
        report = tracker.track(result(), metric="mae")
        assert report.status == "degraded" and report.error.code == "EXECUTION_FAILED"
        assert uri not in report.model_dump_json()
