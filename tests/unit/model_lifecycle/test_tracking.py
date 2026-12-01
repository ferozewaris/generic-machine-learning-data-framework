import subprocess
import sys
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gmldf.core.config import ConfigError
from gmldf.core.types import RunIdentity, RunResult
from gmldf.model_lifecycle.mlflow_tracking import MLflowTracker, TrackingReport, TrackingSpec


@pytest.mark.parametrize(
    "uri",
    [
        "file:///tmp/mlruns",
        "sqlite:///tmp/tracking.db",
        "http://user:password@example.com",
        "https://example.com?token=secret",
        "https://example.com#secret",
        "example.com",
    ],
)
def test_tracking_settings_require_explicit_credential_free_http_endpoint(uri):
    with pytest.raises(ValidationError):
        TrackingSpec(uri=uri, experiment="test", mode="required")


def test_tracking_module_and_base_import_do_not_import_mlflow():
    response = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import gmldf; import gmldf.model_lifecycle.mlflow_tracking; "
                "import gmldf.model_lifecycle.mlflow_registry; "
                "assert not any(n == 'mlflow' or n.startswith('mlflow.') for n in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert response.returncode == 0, response.stderr


def test_tracking_rejects_nonterminal_result_before_creating_remote_runs():
    now = datetime.now(timezone.utc)
    value = RunResult(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        status="running",
        started_at=now,
    )
    tracker = MLflowTracker(
        TrackingSpec(
            uri="http://127.0.0.1:5000",
            experiment="test",
            mode="best_effort",
        )
    )
    with pytest.raises(ConfigError, match="terminal_result_required"):
        tracker.track(value, metric="mae")


@pytest.mark.parametrize(
    "values",
    [
        {"status": "succeeded"},
        {"status": "succeeded", "parent_run_id": "run", "error": {"code": "EXECUTION_FAILED"}},
        {"status": "degraded"},
    ],
)
def test_tracking_report_cannot_claim_inconsistent_outcomes(values):
    with pytest.raises(ValidationError):
        TrackingReport.model_validate(values)
