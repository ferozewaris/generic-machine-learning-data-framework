import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, PipelinePayload, RunContext, RunIdentity, TrainingResult
from gmldf.model_lifecycle.local import save


def digest(content):
    return "sha256:" + hashlib.sha256(content).hexdigest()


@pytest.fixture
def training(tmp_path):
    content = b'{"value": 7.0}'
    evaluated = ArtifactRef(
        uri="memory://run/evaluated",
        version="evaluated",
        kind="model",
        checksum=digest(content),
        producing_run_id="run",
    )
    pipeline = PipelinePayload(
        task="forecasting",
        format="test-json-v1",
        selected_trial_id="trial_0",
        dependencies={"gmldf": "0.1.0a1"},
        preprocessing=[],
        checksum=digest(content),
    ).with_content(content)
    result = TrainingResult(
        evaluated_model=evaluated,
        model=evaluated,
        assessment={
            "model": evaluated,
            "metric": "mae",
            "greater_is_better": False,
            "validation_score": 1.5,
            "test_score": 2.5,
        },
        candidates=[
            {
                "trial_id": "trial_0",
                "algorithm": "naive.last",
                "parameters": {},
                "status": "succeeded",
                "validation_score": 1.5,
                "fit_count": 1,
                "defaults_version": "naive.last.v1",
                "split_id": "sha256:" + "a" * 64,
            }
        ],
        resolved_search=[
            {"algorithm": "naive.last", "defaults_version": "naive.last.v1", "domain": {}}
        ],
        feature_signature=[{"name": "date", "dtype": "timestamp", "nullable": False}],
        evaluated_fit={
            "dataset_ids": ["raw"],
            "row_count": 8,
            "source_versions": {"raw": "v1"},
            "cutoff": datetime(2024, 1, 8, tzinfo=timezone.utc),
        },
        predictions={
            "id": "test_predictions",
            "engine": "pandas",
            "materialization": "memory",
            "columns": [
                {"name": "timestamp", "dtype": "timestamp"},
                {"name": "prediction", "dtype": "float64"},
            ],
            "row_count": 2,
        },
        pipeline=pipeline,
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "b" * 64,
            code_version="test",
            environment={"python": "3.11.18", "gmldf": "0.1.0a1"},
        ),
        artifact_root=tmp_path.as_uri(),
        allowed_capabilities=["local_model_bundle_save"],
    )
    return result, context


def artifact_path(reference):
    return Path(unquote(urlsplit(reference.uri).path))


def test_store_publishes_complete_checksum_bound_bundle_from_core_result(training):
    result, context = training
    reference = save(result, context)
    path = artifact_path(reference)
    assert reference.kind == "model"
    assert reference.producing_run_id == "run"
    assert reference.checksum == digest(path.read_bytes())
    assert path.stat().st_mode & 0o077 == 0
    with ZipFile(path) as bundle:
        assert set(bundle.namelist()) == {
            "manifest.json",
            "pipeline.bin",
            "metrics.json",
            "trials.json",
        }
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["schema_version"] == 1
        assert manifest["identity"] == context.identity.model_dump(mode="json")
        assert manifest["training_result"] == result.model_dump(mode="json")
        assert bundle.read("pipeline.bin") == result.pipeline.content
        assert json.loads(bundle.read("metrics.json")) == result.assessment.model_dump(mode="json")
        assert json.loads(bundle.read("trials.json")) == {
            "candidates": [item.model_dump(mode="json") for item in result.candidates],
            "resolved_search": [item.model_dump(mode="json") for item in result.resolved_search],
        }
        assert set(manifest["checksums"]) == {"pipeline.bin", "metrics.json", "trials.json"}
        for name, checksum in manifest["checksums"].items():
            assert digest(bundle.read(name)) == checksum
    assert result.model.uri == "memory://run/evaluated"
    assert sorted(path.name for path in path.parent.iterdir()) == [path.name]


def test_saved_bundles_are_immutable_and_have_distinct_identities(training):
    result, context = training
    first = save(result, context)
    original = artifact_path(first).read_bytes()
    second = save(result, context)
    assert first.uri != second.uri
    assert first.version != second.version
    assert artifact_path(first).read_bytes() == original
    assert artifact_path(second).is_file()


@pytest.mark.parametrize("change", ["metadata_only", "missing_pipeline", "checksum", "run"])
def test_invalid_payload_is_rejected_before_publication(training, change):
    result, context = training
    if change == "metadata_only":
        result = TrainingResult.model_validate_json(result.model_dump_json())
    elif change == "missing_pipeline":
        result = result.model_copy(update={"pipeline": None})
    elif change == "checksum":
        result.pipeline._content = b"corrupt"
    else:
        context = context.model_copy(
            update={"identity": context.identity.model_copy(update={"run_id": "other"})}
        )
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []


def test_policy_denial_precedes_bundle_validation_and_filesystem_access(training):
    result, context = training
    context = context.model_copy(
        update={"allowed_capabilities": [], "artifact_root": "file:///no/such/root"}
    )
    with pytest.raises(FrameworkError) as caught:
        save(result.model_copy(update={"pipeline": None}), context)
    assert caught.value.error.code == "POLICY_DENIED"


def test_corrupt_staged_bytes_are_not_published(training, monkeypatch):
    result, context = training
    original = Path.write_bytes

    def corrupt(path, content):
        return original(path, b"corrupt")

    monkeypatch.setattr(Path, "write_bytes", corrupt)
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []


def test_bundle_archive_identity_is_recorded_in_manifest(training):
    result, context = training
    reference = save(result, context)
    with ZipFile(artifact_path(reference)) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
    assert manifest["bundle_version"] == reference.version


def test_serialization_failure_never_exposes_incomplete_bundle(training, monkeypatch):
    result, context = training

    def fail(*args, **kwargs):
        raise RuntimeError("SENTINEL-PRIVATE-SERIALIZER")

    monkeypatch.setattr(ZipFile, "writestr", fail)
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert "SENTINEL" not in str(caught.value)
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []


@pytest.mark.parametrize("limit", ["MAX_PIPELINE_BYTES", "MAX_METADATA_BYTES"])
def test_bundle_size_limits_reject_before_filesystem_changes(training, monkeypatch, limit):
    from gmldf.model_lifecycle import bundles

    result, context = training
    monkeypatch.setattr(bundles, limit, 4)
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "RESOURCE_LIMIT"
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []


def test_model_reference_must_identify_the_actual_pipeline_bytes(training):
    result, context = training
    incorrect = result.model.model_copy(update={"checksum": "sha256:" + "e" * 64})
    result = result.model_copy(
        update={
            "model": incorrect,
            "evaluated_model": incorrect,
            "assessment": result.assessment.model_copy(update={"model": incorrect}),
        }
    )
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []


def test_store_preserves_evaluated_report_separately_from_refit_identity(training):
    result, context = training
    evaluated = save(result, context)
    content = b'{"value": 9.0}'
    refit = result.model.model_copy(
        update={"uri": "memory://run/refit", "version": "refit", "checksum": digest(content)}
    )
    pipeline = result.pipeline.model_copy(update={"checksum": digest(content)}).with_content(
        content
    )
    refitted = TrainingResult.model_validate(
        {
            **result.model_dump(),
            "evaluated_model": evaluated,
            "model": refit,
            "refit_model": refit,
            "assessment": result.assessment.model_copy(update={"model": evaluated}),
            "refit_fit": {
                "dataset_ids": ["raw"],
                "row_count": 10,
                "cutoff": datetime(2024, 1, 10, tzinfo=timezone.utc),
            },
            "pipeline": pipeline,
        }
    )
    reference = save(refitted, context)
    assert reference.uri != evaluated.uri
    with ZipFile(artifact_path(reference)) as bundle:
        report = json.loads(bundle.read("manifest.json"))["training_result"]
    assert report["model"] == refit.model_dump(mode="json")
    assert (
        report["evaluated_model"]
        == report["assessment"]["model"]
        == evaluated.model_dump(mode="json")
    )
    assert report["evaluated_fit"]["row_count"] == 8
    assert report["refit_fit"]["row_count"] == 10
    assert report["assessment"]["test_score"] == 2.5


def test_store_never_overwrites_an_existing_immutable_bundle(training, monkeypatch):
    from types import SimpleNamespace

    from gmldf.model_lifecycle import local

    result, context = training
    monkeypatch.setattr(local, "uuid4", lambda: SimpleNamespace(hex="1" * 32))
    reference = save(result, context)
    original = artifact_path(reference).read_bytes()
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert caught.value.receipt.commit_status == "not_committed"
    assert artifact_path(reference).read_bytes() == original
    assert len(list(artifact_path(reference).parent.iterdir())) == 1


def test_remote_artifact_root_is_not_silently_converted_to_local_path(training):
    result, context = training
    context = context.model_copy(update={"artifact_root": "s3://bucket/models"})
    with pytest.raises(FrameworkError) as caught:
        save(result, context)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "artifact_root"


def test_bundle_save_imports_no_automl_or_backend_modules(training, tmp_path):
    import base64
    import subprocess
    import sys
    import textwrap

    result, context = training
    script = textwrap.dedent("""
        import base64, sys
        class Block:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith("gmldf.automl") or fullname.split(".")[0] in {"pandas", "numpy", "statsmodels", "sklearn", "mlflow"}:
                    raise AssertionError("unexpected backend or orchestration import")
        sys.meta_path.insert(0, Block())
        from gmldf.core.types import TrainingResult, RunContext
        from gmldf.model_lifecycle.local import save
        result = TrainingResult.model_validate_json(sys.argv[1])
        payload = result.pipeline.with_content(base64.b64decode(sys.argv[3]))
        result = result.model_copy(update={"pipeline": payload})
        context = RunContext.model_validate_json(sys.argv[2])
        print(save(result, context).model_dump_json())
    """)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            result.model_dump_json(),
            context.model_dump_json(),
            base64.b64encode(result.pipeline.content).decode(),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    reference = ArtifactRef.model_validate_json(completed.stdout)
    assert artifact_path(reference).is_file()


def test_incomplete_archive_is_rejected_before_publication(training, monkeypatch):
    result, context = training
    original = ZipFile.writestr

    def omit_pipeline(archive, name, value, *args, **kwargs):
        if name != "pipeline.bin":
            return original(archive, name, value, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "writestr", omit_pipeline)
    with pytest.raises(FrameworkError):
        save(result, context)
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []
