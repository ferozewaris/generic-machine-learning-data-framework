"""Explicit optional MLflow tracking; no fluent global run or autologging state."""

import json
import math
import os
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from gmldf.automl.workers import TrainingBudget, run_in_worker
from gmldf.core.config import METRIC_DIRECTIONS, ConfigError, Spec, Text
from gmldf.core.errors import ErrorInfo, FrameworkError
from gmldf.core.secrets import redact
from gmldf.core.types import Manifest, RunContext, RunResult, SafeURI


class TrackingSpec(Spec):
    uri: SafeURI
    experiment: Text
    mode: Literal["required", "best_effort"]
    timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 30.0

    @model_validator(mode="after")
    def http_server(self):
        if urlsplit(self.uri).scheme not in {"http", "https"}:
            raise ValueError("explicit_http_tracking_server_required")
        return self


class TrackingReport(Manifest):
    status: Literal["succeeded", "degraded"]
    parent_run_id: Text | None = None
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def outcome(self):
        if (self.status == "degraded") != (self.error is not None):
            raise ValueError("tracking_outcome_required")
        if self.status == "succeeded" and not self.parent_run_id:
            raise ValueError("tracking_parent_required")
        return self


class MLflowTracker:
    def __init__(self, spec: TrackingSpec):
        self.spec = TrackingSpec.model_validate(spec.model_dump())

    def validate(self):
        try:
            if version("mlflow-skinny") != "3.18.0":
                raise ValueError("verified_mlflow_profile_required")
        except (PackageNotFoundError, ValueError) as cause:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="tracking.dependencies") from cause

    def track(self, result: RunResult, *, metric: str, context: RunContext | None = None):
        if metric not in METRIC_DIRECTIONS:
            raise ConfigError("tracking.metric", "known_metric_required")
        result = RunResult.model_validate_json(result.model_dump_json())
        if result.status not in {"succeeded", "failed", "cancelled"}:
            raise ConfigError("tracking", "terminal_result_required")
        context = context or RunContext(identity=result.identity, artifact_root="file:///tmp")
        try:
            self.validate()
            parent = run_in_worker(
                _track,
                self.spec,
                result,
                metric,
                budget=TrainingBudget(context, self.spec.timeout_seconds),
            )
            return TrackingReport(status="succeeded", parent_run_id=parent)
        except Exception as cause:
            error = ErrorInfo(code="EXECUTION_FAILED", path="tracking")
            if self.spec.mode == "required":
                raise FrameworkError(**error.model_dump(exclude={"message"})) from cause
            return TrackingReport(status="degraded", error=error)


def _track(spec, result, metric):
    # Only the owned worker changes SDK retry/timeout settings.
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(math.ceil(spec.timeout_seconds))
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=spec.uri)
    experiment = client.get_experiment_by_name(spec.experiment)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(spec.experiment)
    )
    parent = client.create_run(
        experiment_id,
        tags={
            "mlflow.runName": result.identity.run_id,
            "gmldf.run_id": result.identity.run_id,
            "gmldf.attempt_id": result.identity.attempt_id,
            "gmldf.code_version": result.identity.code_version,
            "gmldf.config_digest": result.identity.config_digest,
            "gmldf.metric": metric,
            "gmldf.greater_is_better": str(METRIC_DIRECTIONS[metric]).lower(),
            "gmldf.outcome": result.status,
        },
    ).info.run_id
    try:
        client.log_dict(parent, redact(result.model_dump(mode="json")), "result.json")
        for trial in result.trials:
            child = client.create_run(
                experiment_id,
                tags={
                    "mlflow.parentRunId": parent,
                    "mlflow.runName": trial.trial_id,
                    "gmldf.trial_id": trial.trial_id,
                    "gmldf.algorithm": trial.algorithm,
                    "gmldf.outcome": trial.status,
                },
            ).info.run_id
            try:
                for name, value in redact(trial.parameters).items():
                    client.log_param(child, name, json.dumps(value, separators=(",", ":")))
                for name in ("validation_score", "fit_count", "duration_seconds"):
                    value = getattr(trial, name)
                    if value is not None:
                        client.log_metric(child, name, value)
                client.log_dict(child, redact(trial.model_dump(mode="json")), "trial.json")
            except Exception:
                client.set_terminated(child, status="FAILED")
                raise
            client.set_terminated(
                child, status="FINISHED" if trial.status == "succeeded" else "FAILED"
            )
        if result.training is not None:
            client.log_metric(
                parent, "validation_score", result.training.assessment.validation_score
            )
            if result.training.assessment.test_score is not None:
                client.log_metric(parent, "test_score", result.training.assessment.test_score)
        client.set_terminated(
            parent,
            status={"succeeded": "FINISHED", "failed": "FAILED", "cancelled": "KILLED"}[
                result.status
            ],
        )
        return parent
    except Exception:
        client.set_terminated(parent, status="FAILED")
        raise
