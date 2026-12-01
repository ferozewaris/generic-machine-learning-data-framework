import json

import pytest
from pydantic import ValidationError

from gmldf.core.types import ArtifactRef, DatasetRef


def test_dataset_json_has_metadata_and_never_an_engine_handle():
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        columns=[{"name": "amount", "dtype": "decimal", "nullable": True}],
        materialization="memory",
        source_uri="file:///tmp/input.csv",
        source_version="sha256:abc",
        row_count=0,
    )
    payload = dataset.model_dump_json()
    assert json.loads(payload)["row_count"] == 0
    assert json.loads(payload)["columns"] == [
        {"name": "amount", "dtype": "decimal", "nullable": True}
    ]
    assert DatasetRef.model_validate_json(payload) == dataset
    with pytest.raises(ValidationError):
        DatasetRef(**{**dataset.model_dump(), "handle": object()})


def test_artifact_reference_preserves_immutable_identity():
    artifact = ArtifactRef(
        uri="file:///tmp/models/run-1/pipeline",
        version="1",
        kind="model",
        checksum="sha256:" + "a" * 64,
        producing_run_id="run-1",
    )
    assert artifact.manifest_schema_version == 1
    assert ArtifactRef.model_validate_json(artifact.model_dump_json()) == artifact
    for change in ({"checksum": "untrusted"}, {"version": ""}, {"manifest_schema_version": 2}):
        with pytest.raises(ValidationError):
            ArtifactRef(**{**artifact.model_dump(), **change})


@pytest.mark.parametrize(
    "uri",
    [
        "https://user:password@host/file",
        "s3://bucket/file?token=SENTINEL",
        "https://host/file#password",
        "https://[invalid",
        "",
    ],
)
def test_references_reject_locations_that_could_leak_credentials(uri):
    with pytest.raises(ValidationError):
        DatasetRef(id="raw", engine="pandas", columns=[], materialization="file", source_uri=uri)


def test_dataset_rejects_duplicate_columns_and_unknown_row_counts_are_explicit():
    dataset = DatasetRef(id="raw", engine="pandas", columns=[], materialization="memory")
    assert dataset.row_count is None
    with pytest.raises(ValidationError):
        DatasetRef(id="raw", engine="pandas", columns=[], materialization="memory", row_count=-1)
    with pytest.raises(ValidationError):
        DatasetRef(
            id="raw",
            engine="pandas",
            materialization="memory",
            columns=[{"name": "x", "dtype": "int64"}, {"name": "x", "dtype": "string"}],
        )


def artifact(version="evaluated"):
    return ArtifactRef(
        uri=f"file:///tmp/models/{version}",
        version=version,
        kind="model",
        checksum="sha256:" + "a" * 64,
        producing_run_id="train-1",
    )


def training_values():
    evaluated = artifact()
    return {
        "evaluated_model": evaluated,
        "model": evaluated,
        "assessment": {
            "model": evaluated,
            "metric": "mae",
            "greater_is_better": False,
            "validation_score": 0.2,
            "test_score": 0.3,
        },
        "candidates": [
            {
                "trial_id": "trial-1",
                "algorithm": "arima",
                "status": "succeeded",
                "parameters": {"p": 1},
                "validation_score": 0.2,
            }
        ],
        "resolved_search": [
            {
                "algorithm": "arima",
                "defaults_version": "1",
                "domain": {"p": [0, 1]},
            }
        ],
        "feature_signature": [{"name": "y", "dtype": "float64"}],
        "evaluated_fit": {
            "dataset_ids": ["train"],
            "row_count": 100,
            "cutoff": "2026-01-01T00:00:00Z",
        },
        "predictions": {
            "id": "predictions",
            "engine": "pandas",
            "columns": [],
            "materialization": "memory",
        },
    }


def test_training_json_preserves_evaluation_and_distinct_refit_provenance():
    from gmldf.core.types import TrainingResult

    values = training_values()
    evaluated = TrainingResult.model_validate_json(
        json.dumps(values, default=lambda x: x.model_dump(mode="json"))
    )
    assert evaluated.model == evaluated.evaluated_model
    assert evaluated.refit_model is None
    assert evaluated.assessment.greater_is_better is False
    assert evaluated.resolved_search[0].defaults_version == "1"
    assert TrainingResult.model_validate_json(evaluated.model_dump_json()) == evaluated
    values.update(
        refit_model=artifact("refit"),
        model=artifact("refit"),
        refit_fit={"dataset_ids": ["all"], "row_count": 140},
    )
    refitted = TrainingResult.model_validate_json(
        json.dumps(values, default=lambda x: x.model_dump(mode="json"))
    )
    assert refitted.assessment.model == refitted.evaluated_model
    assert refitted.model == refitted.refit_model
    assert refitted.refit_fit.row_count == 140
    assert refitted.evaluated_fit.row_count == 100


@pytest.mark.parametrize(
    "change",
    [
        {"model": artifact("other")},
        {"refit_model": artifact()},
        {"refit_model": artifact("refit")},
        {"refit_fit": {"dataset_ids": ["all"], "row_count": 140}},
        {
            "assessment": {
                "model": artifact("other"),
                "metric": "mae",
                "greater_is_better": False,
                "validation_score": 0.2,
            }
        },
    ],
)
def test_training_rejects_misattributed_model_evidence(change):
    from gmldf.core.types import TrainingResult

    with pytest.raises(ValidationError):
        TrainingResult.model_validate_json(
            json.dumps({**training_values(), **change}, default=lambda x: x.model_dump(mode="json"))
        )


def test_prediction_json_links_exact_model_and_output_without_model_handle():
    from gmldf.core.types import PredictionResult

    result = PredictionResult(
        model=artifact(),
        predictions=DatasetRef(id="p", engine="pandas", columns=[], materialization="memory"),
    )
    assert PredictionResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        PredictionResult(**{**result.model_dump(), "model_handle": object()})


@pytest.mark.parametrize(
    "uri", ["password=SENTINEL", "https:////user:password@host/file", "file:relative"]
)
def test_manifest_uris_require_a_valid_absolute_uri(uri):
    with pytest.raises(ValidationError):
        DatasetRef(id="raw", engine="pandas", columns=[], materialization="file", source_uri=uri)


@pytest.mark.parametrize("version", [True, 1.0, "1", 2])
def test_manifest_versions_require_integer_one(version):
    from gmldf.core.types import PredictionResult, TrainingResult

    with pytest.raises(ValidationError):
        ArtifactRef(**{**artifact().model_dump(), "manifest_schema_version": version})
    with pytest.raises(ValidationError):
        PredictionResult(
            model=artifact(),
            predictions=DatasetRef(id="p", engine="pandas", columns=[], materialization="memory"),
            schema_version=version,
        )
    with pytest.raises(ValidationError):
        TrainingResult.model_validate_json(
            json.dumps(
                {**training_values(), "schema_version": version},
                default=lambda x: x.model_dump(mode="json"),
            )
        )


def test_bound_dataset_keeps_native_handle_private_and_out_of_json():
    metadata = DatasetRef(id="raw", engine="pandas", columns=[], materialization="memory")
    native = object()
    bound = metadata.with_handle(native)
    assert bound.handle is native
    assert metadata.handle is None
    assert "handle" not in bound.model_dump_json()
    assert "object at" not in repr(bound)
    restored = DatasetRef.model_validate_json(bound.model_dump_json())
    assert restored.handle is None
    assert restored.model_dump() == metadata.model_dump()


def test_candidate_record_retains_fit_accounting_seed_and_split_identity():
    from gmldf.core.types import CandidateRecord

    record = CandidateRecord(
        trial_id="trial",
        algorithm="naive.last",
        status="succeeded",
        parameters={},
        validation_score=1.0,
        seed=42,
        fit_count=1,
        duration_seconds=0.25,
        split_id="sha256:" + "a" * 64,
    )
    restored = CandidateRecord.model_validate_json(record.model_dump_json())
    assert restored == record
    assert restored.fit_count == 1
    assert restored.seed == 42
    assert restored.duration_seconds == 0.25


@pytest.mark.parametrize(
    "field,value",
    [
        ("fit_count", -1),
        ("fit_count", True),
        ("duration_seconds", -0.1),
        ("duration_seconds", float("inf")),
        ("split_id", "unverified"),
    ],
)
def test_candidate_accounting_rejects_invalid_metadata(field, value):
    from gmldf.core.types import CandidateRecord

    with pytest.raises(ValidationError):
        CandidateRecord(
            trial_id="trial",
            algorithm="naive.last",
            status="succeeded",
            parameters={},
            **{field: value},
        )


def test_pipeline_payload_binds_exact_bytes_without_serializing_content():
    import hashlib

    from gmldf.core.types import PipelinePayload

    content = b"synthetic-fitted-pipeline"
    checksum = "sha256:" + hashlib.sha256(content).hexdigest()
    metadata = PipelinePayload(
        task="forecasting",
        format="naive-json-v1",
        selected_trial_id="trial-1",
        dependencies={"pandas": "3.1.1"},
        preprocessing=[],
        checksum=checksum,
    )
    payload = metadata.with_content(content)
    assert metadata.content is None
    assert payload.content == content
    assert payload.checksum == checksum
    serialized = payload.model_dump_json()
    assert "synthetic-fitted-pipeline" not in serialized
    assert "content" not in serialized
    restored = PipelinePayload.model_validate_json(serialized)
    assert restored.content is None
    assert restored.model_dump() == metadata.model_dump()
    with pytest.raises(ValueError, match="pipeline_content_checksum_mismatch"):
        metadata.with_content(b"wrong")
    with pytest.raises(TypeError, match="pipeline_bytes_required"):
        metadata.with_content(bytearray(content))


def test_training_pipeline_metadata_identifies_the_selected_successful_trial():
    import hashlib

    from gmldf.core.types import PipelinePayload, TrainingResult

    pipeline = PipelinePayload(
        task="forecasting",
        format="naive-json-v1",
        selected_trial_id="trial-1",
        dependencies={"pandas": "3.1.1"},
        preprocessing=[],
        checksum="sha256:" + hashlib.sha256(b"pipeline").hexdigest(),
    ).with_content(b"pipeline")
    values = TrainingResult.model_validate_json(
        json.dumps(training_values(), default=lambda item: item.model_dump(mode="json"))
    ).model_dump()
    result = TrainingResult.model_validate({**values, "pipeline": pipeline})
    assert result.pipeline.content == b"pipeline"
    restored = TrainingResult.model_validate_json(result.model_dump_json())
    assert restored.pipeline.content is None
    assert restored.pipeline.model_dump() == pipeline.model_dump()
    for changes in [{"selected_trial_id": "unknown"}, {"selected_trial_id": "trial-2"}]:
        with pytest.raises(ValidationError):
            TrainingResult.model_validate(
                {**values, "pipeline": pipeline.model_copy(update=changes)}
            )
    values["candidates"][0].update(status="failed", error={"code": "EXECUTION_FAILED"})
    with pytest.raises(ValidationError):
        TrainingResult.model_validate({**values, "pipeline": pipeline})


@pytest.mark.parametrize("change", ["score", "duplicate"])
def test_pipeline_trial_identity_requires_unique_matching_validation_evidence(change):
    import hashlib

    from gmldf.core.types import PipelinePayload, TrainingResult

    values = TrainingResult.model_validate_json(
        json.dumps(training_values(), default=lambda item: item.model_dump(mode="json"))
    ).model_dump()
    values["pipeline"] = PipelinePayload(
        task="forecasting",
        format="naive-json-v1",
        selected_trial_id="trial-1",
        dependencies={"pandas": "3.1.1"},
        preprocessing=[],
        checksum="sha256:" + hashlib.sha256(b"pipeline").hexdigest(),
    )
    if change == "score":
        values["assessment"]["validation_score"] = 0.4
    else:
        values["candidates"].append(dict(values["candidates"][0]))
    with pytest.raises(ValidationError, match="selected_pipeline_trial_mismatch"):
        TrainingResult.model_validate(values)


@pytest.mark.parametrize("refit", [False, True])
def test_published_model_reference_preserves_evaluation_and_native_bindings(refit):
    from gmldf.core.types import TrainingResult

    values = training_values()
    if refit:
        values.update(
            model=artifact("refit"),
            refit_model=artifact("refit"),
            refit_fit={"dataset_ids": ["all"], "row_count": 140},
        )
    result = TrainingResult.model_validate_json(
        json.dumps(values, default=lambda item: item.model_dump(mode="json"))
    )
    native = object()
    result = result.model_copy(update={"predictions": result.predictions.with_handle(native)})
    published = artifact("published")
    updated = result.with_model_reference(published)
    assert updated.model == published
    assert updated.predictions.handle is native
    assert updated.evaluated_fit == result.evaluated_fit
    assert updated.candidates == result.candidates
    if refit:
        assert updated.refit_model == published
        assert updated.assessment == result.assessment
        assert updated.evaluated_model == result.evaluated_model
    else:
        assert updated.evaluated_model == published
        assert updated.assessment.model == published
        assert updated.assessment.test_score == result.assessment.test_score
    assert result.model != published


def test_published_model_reference_cannot_change_kind_or_producing_run():
    from gmldf.core.types import TrainingResult

    result = TrainingResult.model_validate_json(
        json.dumps(training_values(), default=lambda item: item.model_dump(mode="json"))
    )
    for change in [
        {"kind": "report"},
        {"producing_run_id": "other"},
        {"uri": "memory://run/unpublished"},
    ]:
        with pytest.raises(ValueError, match="published_model_identity_required"):
            result.with_model_reference(artifact("published").model_copy(update=change))


@pytest.mark.parametrize("refit", [False, True])
def test_run_result_exposes_selected_training_result_with_bound_evidence(refit):
    from datetime import datetime, timezone

    from gmldf.core.types import RunIdentity, RunResult, TrainingResult

    values = training_values()
    if refit:
        values.update(
            model=artifact("refit"),
            refit_model=artifact("refit"),
            refit_fit={"dataset_ids": ["all"], "row_count": 140},
        )
    training = TrainingResult.model_validate_json(
        json.dumps(values, default=lambda value: value.model_dump(mode="json"))
    )
    training = training.model_copy(
        update={"predictions": training.predictions.with_handle(object())}
    )
    identity = RunIdentity(
        run_id="train-1",
        attempt_id="attempt",
        config_digest="sha256:" + "b" * 64,
        code_version="test",
        environment={"python": "3.11"},
    )
    artifacts = [training.evaluated_model] + ([training.refit_model] if refit else [])
    result = RunResult(
        identity=identity,
        status="running",
        started_at=datetime.now(timezone.utc),
        training=training,
        trials=training.candidates,
        artifacts=artifacts,
    )
    restored = RunResult.model_validate_json(result.model_dump_json())
    assert restored.training.model == training.model
    assert restored.training.assessment.model == training.evaluated_model
    assert restored.training.predictions.handle is None
    assert restored.training.refit_model == training.refit_model
    assert restored.trials == restored.training.candidates
    for change, reason in (
        ({"artifacts": []}, "training_artifact_required"),
        ({"trials": []}, "training_trial_evidence_mismatch"),
    ):
        with pytest.raises(ValidationError, match=reason):
            RunResult.model_validate({**result.model_dump(), **change})
    metadata_only = RunResult(identity=identity, status="pending")
    assert metadata_only.training is None
    assert "training" not in metadata_only.model_dump()


def test_run_result_retains_artifact_publication_receipts_without_changing_empty_reports():
    from datetime import datetime, timezone

    from gmldf.core.types import RunIdentity, RunResult, WriteReceipt

    identity = RunIdentity(
        run_id="run",
        attempt_id="attempt",
        config_digest="sha256:" + "a" * 64,
        code_version="test",
        environment={"python": "3.11"},
    )
    receipt = WriteReceipt(
        output_id="model_bundle",
        destination="file:///tmp/model.zip",
        mode="error_if_exists",
        commit_status="unknown",
        retry_safety="unknown",
    )
    now = datetime.now(timezone.utc)
    result = RunResult(
        identity=identity,
        status="failed",
        reason="failed",
        started_at=now,
        finished_at=now,
        errors=[{"code": "OUTPUT_INCOMPLETE"}],
        artifact_writes=[receipt],
    )
    assert result.artifact_writes == [receipt]
    assert RunResult.model_validate_json(result.model_dump_json()).artifact_writes == [receipt]
    assert "artifact_writes" not in RunResult(identity=identity, status="pending").model_dump()


def test_unconfirmed_artifact_publication_can_never_form_a_successful_result():
    from datetime import datetime, timezone

    from gmldf.core.types import RunIdentity, RunResult, WriteReceipt

    now = datetime.now(timezone.utc)
    with pytest.raises(ValidationError, match="incomplete_work_cannot_succeed"):
        RunResult(
            identity=RunIdentity(
                run_id="run",
                attempt_id="attempt",
                config_digest="sha256:" + "a" * 64,
                code_version="test",
                environment={"python": "3.11"},
            ),
            status="succeeded",
            reason="completed",
            started_at=now,
            finished_at=now,
            artifact_writes=[
                WriteReceipt(
                    output_id="model_bundle",
                    destination="file:///tmp/model.zip",
                    mode="error_if_exists",
                    commit_status="unknown",
                    retry_safety="unknown",
                )
            ],
        )
