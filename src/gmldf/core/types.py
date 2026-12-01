"""Versioned metadata contracts, independent of compute and model backends."""

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    field_validator,
    model_validator,
)

from gmldf.core.config import Engine, Name, Spec, Text
from gmldf.core.errors import ErrorInfo, RetrySafety
from gmldf.core.secrets import redact
from gmldf.core.uris import SafeURI as SafeURI

SchemaVersion = Annotated[int, Field(ge=1, le=1)]
Checksum = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
DiagnosticLabel = Annotated[Text, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")]


def _safe_source_version(value):
    safe = redact(value)
    if safe != value:
        return safe
    try:
        metadata = json.loads(value)
    except ValueError:
        return safe
    except RecursionError:
        return "[REDACTED]"
    if isinstance(metadata, (dict, list)):
        cleaned = redact(metadata)
        if cleaned != metadata:
            return json.dumps(cleaned, sort_keys=True, separators=(",", ":"))
    return safe


SourceVersionMap = dict[Name, Annotated[Text, AfterValidator(_safe_source_version)] | None]


class Manifest(Spec):
    model_config = ConfigDict(frozen=True)


class ColumnSpec(Manifest):
    name: Text
    dtype: Text
    nullable: bool = True


class DatasetRef(Manifest):
    id: Name
    engine: Engine
    columns: list[ColumnSpec]
    materialization: Literal["memory", "file", "table"]
    source_uri: SafeURI | None = None
    source_version: Text | None = None
    row_count: Annotated[int, Field(ge=0)] | None = None
    _handle: object | None = PrivateAttr(default=None)

    @property
    def handle(self) -> object | None:
        return self._handle

    def with_handle(self, handle: object) -> "DatasetRef":
        bound = self.model_copy()
        bound._handle = handle
        return bound

    @model_validator(mode="after")
    def unique_columns(self):
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("duplicate_column")
        return self


class ArtifactRef(Manifest):
    uri: SafeURI
    version: Text
    kind: Literal["model", "preprocessing", "report", "manifest", "predictions"]
    manifest_schema_version: SchemaVersion = 1
    checksum: Checksum
    producing_run_id: Name


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone_required")
    return value.astimezone(timezone.utc)


UTCTime = Annotated[datetime, AfterValidator(_utc)]


class FitData(Manifest):
    dataset_ids: Annotated[list[Name], Field(min_length=1)]
    row_count: Annotated[int, Field(ge=0)]
    source_versions: dict[str, Text] = Field(default_factory=dict)
    cutoff: UTCTime | None = None


class SearchDomain(Manifest):
    algorithm: Text
    defaults_version: Text
    domain: dict[str, JsonValue]


class FoldScore(Manifest):
    fold_id: Name
    split_id: Checksum
    score: float
    train_rows: Annotated[int, Field(ge=1)]
    validation_rows: Annotated[int, Field(ge=1)]
    train_cutoff: UTCTime | None = Field(default=None, exclude_if=lambda value: value is None)
    validation_start: UTCTime | None = Field(default=None, exclude_if=lambda value: value is None)
    validation_end: UTCTime | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def complete_time_bounds(self):
        present = [
            v is not None for v in (self.train_cutoff, self.validation_start, self.validation_end)
        ]
        if any(present) and not all(present):
            raise ValueError("complete_fold_time_bounds_required")
        if all(present) and not self.train_cutoff < self.validation_start <= self.validation_end:
            raise ValueError("disjoint_ordered_fold_time_bounds_required")
        return self


class CandidateRecord(Manifest):
    defaults_version: Text | None = None
    trial_id: Name
    algorithm: Text
    status: Literal["succeeded", "failed", "skipped"]
    parameters: dict[str, JsonValue]
    validation_score: float | None = None
    error: ErrorInfo | None = None
    seed: int | None = None
    fit_count: Annotated[int, Field(ge=0)] | None = None
    duration_seconds: Annotated[float, Field(ge=0)] | None = None
    split_id: Checksum | None = None
    fold_scores: list[FoldScore] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def fold_accounting(self):
        if self.fold_scores:
            ids = [fold.fold_id for fold in self.fold_scores]
            if len(set(ids)) != len(ids):
                raise ValueError("unique_fold_ids_required")
            if self.fit_count is None or self.fit_count < len(ids):
                raise ValueError("known_fold_fit_count_required")
            if self.status == "succeeded" and (
                self.fit_count != len(ids) or self.validation_score is None
            ):
                raise ValueError("complete_successful_cv_accounting_required")
        return self


class Assessment(Manifest):
    model: ArtifactRef
    metric: Text
    greater_is_better: bool
    validation_score: float
    test_score: float | None = None
    protocol: Name | None = Field(default=None, exclude_if=lambda value: value is None)
    row_count: Annotated[int, Field(ge=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    split_id: Checksum | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def complete_population(self):
        present = [value is not None for value in (self.protocol, self.row_count, self.split_id)]
        if any(present) and not all(present):
            raise ValueError("complete_assessment_population_required")
        return self


class PipelinePayload(Manifest):
    task: Literal["classification", "regression", "forecasting", "clustering"]
    format: Text
    selected_trial_id: Name
    dependencies: Annotated[dict[Text, Text], Field(min_length=1)]
    preprocessing: list[Text]
    class_labels: list[str | int] = Field(default_factory=list, exclude_if=lambda value: not value)
    checksum: Checksum
    _content: bytes | None = PrivateAttr(default=None)

    @property
    def content(self) -> bytes | None:
        return self._content

    def with_content(self, content: bytes) -> "PipelinePayload":
        if not isinstance(content, bytes):
            raise TypeError("pipeline_bytes_required")
        if "sha256:" + hashlib.sha256(content).hexdigest() != self.checksum:
            raise ValueError("pipeline_content_checksum_mismatch")
        bound = self.model_copy()
        bound._content = content
        return bound


class TrainingResult(Manifest):
    schema_version: SchemaVersion = 1
    evaluated_model: ArtifactRef
    refit_model: ArtifactRef | None = None
    model: ArtifactRef
    assessment: Assessment
    candidates: Annotated[list[CandidateRecord], Field(min_length=1)]
    resolved_search: Annotated[list[SearchDomain], Field(min_length=1)]
    feature_signature: list[ColumnSpec]
    evaluated_fit: FitData
    refit_fit: FitData | None = None
    predictions: DatasetRef
    pipeline: PipelinePayload | None = Field(default=None, exclude_if=lambda value: value is None)
    assessment_fit_count: Annotated[int, Field(ge=0)] | None = None
    assessment_duration_seconds: Annotated[float, Field(ge=0)] | None = None

    refit_fit_count: Annotated[int, Field(ge=0)] | None = None
    refit_duration_seconds: Annotated[float, Field(ge=0)] | None = None

    def with_model_reference(self, reference: ArtifactRef) -> "TrainingResult":
        reference = ArtifactRef.model_validate_json(reference.model_dump_json())
        if (
            reference.kind != "model"
            or reference.producing_run_id != self.model.producing_run_id
            or urlsplit(reference.uri).scheme == "memory"
        ):
            raise ValueError("published_model_identity_required")
        updates = {"model": reference}
        if self.refit_model is None:
            updates.update(
                evaluated_model=reference,
                assessment=self.assessment.model_copy(update={"model": reference}),
            )
        else:
            updates["refit_model"] = reference
        return TrainingResult.model_validate(
            {
                **self.model_dump(),
                "pipeline": self.pipeline,
                "predictions": self.predictions,
                **updates,
            }
        )

    @model_validator(mode="after")
    def model_evidence(self):
        if self.assessment.model != self.evaluated_model:
            raise ValueError("assessment_model_mismatch")
        if (self.refit_model is None) != (self.refit_fit is None):
            raise ValueError("refit_provenance_required")
        if self.refit_model is not None and self.refit_model.uri == self.evaluated_model.uri:
            raise ValueError("distinct_refit_identity_required")
        expected = self.refit_model if self.refit_model is not None else self.evaluated_model
        if self.model != expected:
            raise ValueError("returned_model_mismatch")
        if self.pipeline is not None:
            selected = [
                record
                for record in self.candidates
                if record.trial_id == self.pipeline.selected_trial_id
            ]
            if (
                len(selected) != 1
                or selected[0].status != "succeeded"
                or selected[0].validation_score != self.assessment.validation_score
            ):
                raise ValueError("selected_pipeline_trial_mismatch")
        return self


class PredictionResult(Manifest):
    schema_version: SchemaVersion = 1
    model: ArtifactRef
    predictions: DatasetRef


class RunIdentity(Manifest):
    model_config = ConfigDict(revalidate_instances="always")

    run_id: Name
    attempt_id: Name
    config_digest: Checksum
    code_version: Text
    environment: Annotated[dict[Text, Text], Field(min_length=1)]

    @field_validator("code_version", "environment")
    @classmethod
    def safe_provenance(cls, value):
        safe = redact(value)
        if type(safe) is not type(value):
            raise ValueError("bounded_identity_metadata_required")
        return safe


class RunEvent(Manifest):
    schema_version: SchemaVersion = 1
    identity: RunIdentity
    entry_point: Name
    engine: Engine
    runtime_profile: Name
    stage_id: Name
    kind: Literal["run", "stage", "trial", "output"] = "stage"
    event: Literal["started", "succeeded", "failed", "skipped", "cancelled", "committed"]
    timestamp: UTCTime
    error: ErrorInfo | None = None
    duration_seconds: Annotated[float, Field(ge=0)] | None = None
    trial_id: Name | None = None
    algorithm: DiagnosticLabel | None = None
    metric: DiagnosticLabel | None = None
    score: float | None = None
    progress_completed: Annotated[int, Field(ge=0)] | None = None
    progress_total: Annotated[int, Field(gt=0)] | None = None
    output_id: Name | None = None
    commit_status: Literal["committed", "not_committed", "unknown"] | None = None
    dataset_versions: dict[DiagnosticLabel, Checksum | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def outcome(self):
        if (self.event == "failed") != (self.error is not None):
            raise ValueError("event_error_mismatch")
        if (self.progress_completed is None) != (self.progress_total is None) or (
            self.progress_total is not None and self.progress_completed > self.progress_total
        ):
            raise ValueError("invalid_event_progress")
        if self.kind == "trial" and (
            self.trial_id is None or self.algorithm is None or self.metric is None
        ):
            raise ValueError("trial_event_identity_required")
        if self.kind == "output" and self.output_id is None:
            raise ValueError("output_event_identity_required")
        if self.event == "committed" and (
            self.kind != "output" or self.commit_status != "committed"
        ):
            raise ValueError("confirmed_output_commit_required")
        return self


class RunContext(Manifest):
    identity: RunIdentity
    entry_point: Name = "python"
    engine_session: object | None = Field(default=None, exclude=True, repr=False)
    artifact_root: SafeURI
    trusted_artifact_roots: list[SafeURI] = Field(default_factory=list)
    deadline: UTCTime | None = None
    allowed_capabilities: list[Name] = Field(default_factory=list)
    credential_resolver: Callable[[str], str] | None = Field(default=None, exclude=True, repr=False)
    cancelled: Callable[[], bool] | None = Field(default=None, exclude=True, repr=False)
    event_recorder: Callable[[RunEvent], None] | None = Field(
        default=None, exclude=True, repr=False
    )
    artifact_saver: Callable[[TrainingResult, "RunContext"], ArtifactRef] | None = Field(
        default=None, exclude=True, repr=False
    )


class WriteReceipt(Manifest):
    output_id: Name
    destination: SafeURI
    mode: Literal["error_if_exists", "overwrite", "append", "upsert"]
    commit_status: Literal["committed", "not_committed", "unknown"]
    retry_safety: RetrySafety = "never"
    row_count: Annotated[int, Field(ge=0)] | None = None
    source_version: Text | None = None
    commit_id: Text | None = None

    @model_validator(mode="after")
    def retry_uncertainty(self):
        if self.commit_status == "unknown" and self.retry_safety == "safe":
            raise ValueError("unknown_commit_cannot_be_retry_safe")
        return self


class StageRecord(Manifest):
    stage_id: Name
    status: Literal["succeeded", "failed", "skipped", "cancelled"]
    started_at: UTCTime | None = None
    finished_at: UTCTime
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def outcome(self):
        if self.status != "skipped" and self.started_at is None:
            raise ValueError("stage_start_required")
        if self.started_at is not None and self.finished_at < self.started_at:
            raise ValueError("negative_duration")
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("stage_error_mismatch")
        return self


class TrackingReport(Manifest):
    status: Literal["succeeded", "degraded", "failed"]
    parent_run_id: Text | None = None
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def outcome(self):
        if (self.status != "succeeded") != (self.error is not None):
            raise ValueError("tracking_outcome_required")
        if self.status == "succeeded" and not self.parent_run_id:
            raise ValueError("tracking_parent_required")
        return self


class ModelResolution(Manifest):
    requested_uri: SafeURI
    model: ArtifactRef


class RunResult(Manifest):
    schema_version: SchemaVersion = 1
    identity: RunIdentity
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"]
    started_at: UTCTime | None = None
    finished_at: UTCTime | None = None
    reason: Literal["completed", "failed", "cancelled"] | None = None
    stages: list[StageRecord] = Field(default_factory=list)
    trials: list[CandidateRecord] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    training: TrainingResult | None = Field(default=None, exclude_if=lambda value: value is None)
    tracking: TrackingReport | None = Field(default=None, exclude_if=lambda value: value is None)
    model_resolution: ModelResolution | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_versions: SourceVersionMap = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    writes: list[WriteReceipt] = Field(default_factory=list)
    artifact_writes: list[WriteReceipt] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    errors: list[ErrorInfo] = Field(default_factory=list)

    @model_validator(mode="after")
    def outcome(self):
        terminal = self.status in {"succeeded", "failed", "cancelled"}
        if terminal:
            if self.started_at is None or self.finished_at is None or self.reason is None:
                raise ValueError("terminal_metadata_required")
            expected = "completed" if self.status == "succeeded" else self.status
            if self.reason != expected or self.finished_at < self.started_at:
                raise ValueError("invalid_terminal_metadata")
        elif self.finished_at is not None or self.reason is not None:
            raise ValueError("nonterminal_metadata_conflict")
        if self.status == "running" and self.started_at is None:
            raise ValueError("run_start_required")
        if self.training is not None:
            references = [self.training.evaluated_model, self.training.refit_model]
            if any(
                reference is not None and reference not in self.artifacts
                for reference in references
            ):
                raise ValueError("training_artifact_required")
            if self.trials != self.training.candidates:
                raise ValueError("training_trial_evidence_mismatch")
        if self.model_resolution is not None and (
            self.model_resolution.model.kind != "model"
            or self.model_resolution.model not in self.artifacts
        ):
            raise ValueError("resolved_model_artifact_required")
        if (self.status == "failed") != bool(self.errors):
            raise ValueError("run_error_mismatch")
        if self.status == "succeeded" and (
            any(stage.status != "succeeded" for stage in self.stages)
            or any(
                write.commit_status != "committed"
                for write in (*self.writes, *self.artifact_writes)
            )
        ):
            raise ValueError("incomplete_work_cannot_succeed")
        return self
