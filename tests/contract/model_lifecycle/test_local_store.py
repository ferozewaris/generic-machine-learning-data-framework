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


def repack(content, change):
    import io

    with ZipFile(io.BytesIO(content)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    change(files)
    with io.BytesIO() as stream:
        with ZipFile(stream, "w") as archive:
            for name, value in files.items():
                archive.writestr(name, value)
        return stream.getvalue()


def test_trusted_bundle_read_restores_bound_bytes_without_native_loading(training):
    from gmldf.model_lifecycle.local import read_bundle

    result, context = training
    reference = save(result, context)
    context = context.model_copy(
        update={
            "allowed_capabilities": ["local_model_bundle_load"],
            "trusted_artifact_roots": [context.artifact_root],
        }
    )
    manifest = read_bundle(reference, context)
    assert manifest.bundle_version == reference.version
    assert manifest.training_result.model_dump() == result.model_dump()
    assert manifest.training_result.pipeline.content == result.pipeline.content
    assert manifest.training_result.predictions.handle is None


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "pipeline",
        "metrics",
        "trials",
        "checksum_keys",
        "preprocessing",
        "schema",
        "model_checksum",
        "run",
        "duplicate_json",
        "compressed",
        "duplicate_entry",
        "comment",
        "truncated",
        "directory_size",
    ],
)
def test_decoder_rejects_malformed_or_inconsistent_archives(training, change):
    import io
    import struct
    from zipfile import ZIP_DEFLATED

    from gmldf.model_lifecycle.bundles import decode_bundle, encode_bundle

    result, context = training
    original = encode_bundle(result, context.identity, bundle_version="v1")

    def modify(files):
        if change == "missing":
            del files["trials.json"]
        elif change == "extra":
            files["../escape"] = b"unwanted"
        elif change in {"pipeline", "metrics", "trials"}:
            name = {"pipeline": "pipeline.bin", "metrics": "metrics.json", "trials": "trials.json"}[
                change
            ]
            files[name] += b"corrupt"
            # Consistent file hashes do not excuse contradictory evidence.
            manifest = json.loads(files["manifest.json"])
            manifest["checksums"][name] = digest(files[name])
            files["manifest.json"] = json.dumps(manifest).encode()
        else:
            manifest = json.loads(files["manifest.json"])
            if change == "checksum_keys":
                del manifest["checksums"]["trials.json"]
            elif change == "preprocessing":
                del manifest["training_result"]["pipeline"]["preprocessing"]
            elif change == "schema":
                manifest["schema_version"] = 2
            elif change == "model_checksum":
                for name in ("model", "evaluated_model"):
                    manifest["training_result"][name]["checksum"] = "sha256:" + "e" * 64
                manifest["training_result"]["assessment"]["model"]["checksum"] = (
                    "sha256:" + "e" * 64
                )
            elif change == "run":
                manifest["identity"]["run_id"] = "other"
            files["manifest.json"] = json.dumps(manifest).encode()
            if change == "duplicate_json":
                files["manifest.json"] = files["manifest.json"].replace(
                    b'"schema_version": 1', b'"schema_version": 1, "schema_version": 1', 1
                )

    if change in {"compressed", "duplicate_entry", "comment"}:
        with ZipFile(io.BytesIO(original)) as archive, io.BytesIO() as stream:
            with ZipFile(
                stream, "w", compression=ZIP_DEFLATED if change == "compressed" else 0
            ) as target:
                for name in archive.namelist():
                    target.writestr(name, archive.read(name))
                if change == "duplicate_entry":
                    with pytest.warns(UserWarning):
                        target.writestr("pipeline.bin", b"duplicate")
                if change == "comment":
                    target.comment = b"unsupported"
            content = stream.getvalue()
    elif change == "truncated":
        content = original[:-1]
    elif change == "directory_size":
        content = original[:-10] + struct.pack("<L", 5000) + original[-6:]
    else:
        content = repack(original, modify)
    with pytest.raises(FrameworkError) as caught:
        decode_bundle(content)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize("field", ["version", "producing_run_id"])
def test_read_bundle_checks_external_identity_before_native_loading(training, field):
    from gmldf.model_lifecycle.local import read_bundle

    result, context = training
    reference = save(result, context).model_copy(update={field: "other"})
    context = context.model_copy(
        update={
            "allowed_capabilities": ["local_model_bundle_load"],
            "trusted_artifact_roots": [context.artifact_root],
        }
    )
    with pytest.raises(FrameworkError) as caught:
        read_bundle(reference, context)
    assert caught.value.error.code == "DATA_INVALID"


def test_local_store_exposes_pure_save_preflight_without_payload_or_files(training):
    from gmldf.model_lifecycle import local

    _, context = training
    assert local.capabilities == (
        local.LOCAL_SAVE,
        local.SPARK_SAVE,
        local.LOCAL_LOAD,
        local.LOCAL_PREDICT,
    )
    local.validate_save(context)
    assert list(Path(unquote(urlsplit(context.artifact_root).path)).iterdir()) == []
    with pytest.raises(FrameworkError) as caught:
        local.validate_save(context.model_copy(update={"artifact_root": "s3://bucket/models"}))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    with pytest.raises(FrameworkError) as caught:
        local.validate_save(context.model_copy(update={"allowed_capabilities": []}))
    assert caught.value.error.code == "POLICY_DENIED"


def test_resolve_approved_uri_returns_exact_published_reference_without_native_loading(
    training, monkeypatch
):
    import pickle

    from gmldf.model_lifecycle.local import resolve

    result, context = training
    reference = save(result, context)
    context = context.model_copy(
        update={
            "trusted_artifact_roots": [context.artifact_root],
            "allowed_capabilities": [*context.allowed_capabilities, "local_model_bundle_load"],
        }
    )
    monkeypatch.setattr(
        pickle, "loads", lambda *a, **kw: pytest.fail("resolution executed native bytes")
    )
    assert resolve(reference.uri, context) == reference


@pytest.mark.parametrize("denial", ["root", "capability", "outside", "credentials", "malformed"])
def test_uri_resolution_preserves_trust_policy_and_safe_errors(training, denial):
    from gmldf.model_lifecycle.local import resolve

    result, context = training
    reference = save(result, context)
    values = {
        "trusted_artifact_roots": [context.artifact_root],
        "allowed_capabilities": [*context.allowed_capabilities, "local_model_bundle_load"],
    }
    uri = reference.uri
    if denial == "root":
        values["trusted_artifact_roots"] = []
    elif denial == "capability":
        values["allowed_capabilities"] = []
    elif denial == "outside":
        values["trusted_artifact_roots"] = [context.artifact_root + "/elsewhere"]
    elif denial == "credentials":
        uri = "file://user:SENTINEL@host/model.zip"
    else:
        artifact_path(reference).write_bytes(b"not-a-bundle")
    with pytest.raises(FrameworkError) as caught:
        resolve(uri, context.model_copy(update=values))
    assert caught.value.error.code == (
        "POLICY_DENIED" if denial in {"root", "capability", "outside"} else "DATA_INVALID"
    )
    assert "SENTINEL" not in str(caught.value)


def test_resolution_pins_content_so_later_replacement_cannot_load(training):
    from gmldf.model_lifecycle.local import read_bundle, resolve

    result, context = training
    reference = save(result, context)
    context = context.model_copy(
        update={
            "trusted_artifact_roots": [context.artifact_root],
            "allowed_capabilities": [*context.allowed_capabilities, "local_model_bundle_load"],
        }
    )
    resolved = resolve(reference.uri, context)
    artifact_path(reference).write_bytes(b"replaced")
    with pytest.raises(FrameworkError) as caught:
        read_bundle(resolved, context)
    assert caught.value.error.path == "model.checksum"


def test_resolution_checksum_memory_failure_is_controlled(training, monkeypatch):
    from gmldf.model_lifecycle import local

    result, context = training
    reference = save(result, context)
    context = context.model_copy(
        update={
            "trusted_artifact_roots": [context.artifact_root],
            "allowed_capabilities": [*context.allowed_capabilities, "local_model_bundle_load"],
        }
    )

    def fail(*args):
        raise MemoryError("PRIVATE")

    monkeypatch.setattr(local, "checksum", fail)
    with pytest.raises(FrameworkError) as caught:
        local.resolve(reference.uri, context)
    assert caught.value.error.code == "RESOURCE_LIMIT"


def test_load_preflight_is_pure_and_exposes_declared_load_predict_capabilities(
    training, monkeypatch
):
    import os

    from gmldf.core.config import ModelSpec
    from gmldf.model_lifecycle import local

    _, context = training
    context = context.model_copy(
        update={
            "trusted_artifact_roots": [context.artifact_root],
            "allowed_capabilities": ["local_model_bundle_load", "local_forecast_predict"],
        }
    )
    monkeypatch.setattr(os, "open", lambda *a, **kw: pytest.fail("preflight opened business file"))
    local.validate_load(ModelSpec(uri=context.artifact_root + "/missing.zip"), context)
    assert {item.operation for item in local.capabilities} == {"save", "load", "predict"}


@pytest.mark.parametrize("denial", ["roots", "load", "predict", "scheme", "uri"])
def test_load_preflight_rejects_unsupported_or_unapproved_intent_before_access(training, denial):
    from gmldf.core.config import ConfigError, ModelSpec
    from gmldf.model_lifecycle import local

    _, context = training
    values = {
        "trusted_artifact_roots": [context.artifact_root],
        "allowed_capabilities": ["local_model_bundle_load", "local_forecast_predict"],
    }
    uri = context.artifact_root + "/missing.zip"
    if denial == "roots":
        values["trusted_artifact_roots"] = []
    elif denial == "load":
        values["allowed_capabilities"].remove("local_model_bundle_load")
    elif denial == "predict":
        values["allowed_capabilities"].remove("local_forecast_predict")
    elif denial == "scheme":
        uri = "https://example.test/model.zip"
    else:
        uri = "file://user:SENTINEL@host/model.zip"
    with pytest.raises((ConfigError, FrameworkError)):
        local.validate_load(ModelSpec(uri=uri), context.model_copy(update=values))


@pytest.mark.parametrize(
    "phase, status",
    [
        ("before_publish", "not_committed"),
        ("after_commit", "committed"),
        ("uncertain_publish", "unknown"),
    ],
)
def test_save_failure_exposes_receipt_and_only_a_confirmed_artifact_reference(
    training, monkeypatch, phase, status
):
    from gmldf.core import local_files
    from gmldf.model_lifecycle.base import SaveFailure

    result, context = training
    if phase == "before_publish":
        original = Path.write_bytes

        def fail_write(path, content):
            if path.name == "output":
                raise OSError("PRIVATE-WRITE-ERROR")
            return original(path, content)

        monkeypatch.setattr(Path, "write_bytes", fail_write)
    elif phase == "after_commit":
        original = local_files.TemporaryDirectory

        class FailedFinalization:
            def __init__(self, *args, **kwargs):
                self.temporary = original(*args, **kwargs)

            def __enter__(self):
                return self.temporary.__enter__()

            def __exit__(self, kind, value, traceback):
                self.temporary.__exit__(kind, value, traceback)
                if kind is None:
                    raise OSError("PRIVATE-CLEANUP-ERROR")

        monkeypatch.setattr(local_files, "TemporaryDirectory", FailedFinalization)
    else:
        original = local_files.os.link

        def uncertain_link(*args, **kwargs):
            original(*args, **kwargs)
            raise OSError("PRIVATE-LINK-RESULT")

        monkeypatch.setattr(local_files.os, "link", uncertain_link)
    with pytest.raises(SaveFailure) as caught:
        save(result, context)
    failure = caught.value
    assert failure.error.code == "OUTPUT_INCOMPLETE"
    assert failure.error.path == "model.bundle"
    assert failure.receipt.commit_status == status
    assert failure.receipt.output_id == "model_bundle"
    assert "PRIVATE" not in str(failure)
    if status == "committed":
        assert failure.reference is not None
        assert failure.reference.uri == failure.receipt.destination
        assert failure.reference.checksum == failure.receipt.commit_id
        assert failure.reference.producing_run_id == context.identity.run_id
        assert digest(artifact_path(failure.reference).read_bytes()) == failure.reference.checksum
    else:
        assert failure.reference is None
        assert failure.receipt.commit_id is None
    if status == "unknown":
        assert failure.error.retry_safety == "unknown"
        assert (
            len(list(Path(context.artifact_root.removeprefix("file://")).glob("*.gmldf.zip"))) == 1
        )


@pytest.mark.parametrize("invalid", ["memory", "unconfirmed", "checksum", "destination", "kind"])
def test_save_failure_rejects_unbound_or_unconfirmed_model_evidence(training, invalid):
    from gmldf.core.types import WriteReceipt
    from gmldf.model_lifecycle.base import SaveFailure

    result, context = training
    reference = result.model.model_copy(update={"uri": context.artifact_root + "/model.zip"})
    receipt = WriteReceipt(
        output_id="model_bundle",
        destination=reference.uri,
        mode="error_if_exists",
        commit_status="committed",
        commit_id=reference.checksum,
    )
    if invalid == "memory":
        reference = reference.model_copy(update={"uri": "memory://run/model"})
        receipt = receipt.model_copy(update={"destination": reference.uri})
    elif invalid == "unconfirmed":
        receipt = receipt.model_copy(update={"commit_status": "unknown"})
    elif invalid == "checksum":
        reference = reference.model_copy(update={"checksum": "invalid-checksum"})
    elif invalid == "destination":
        reference = reference.model_copy(update={"uri": context.artifact_root + "/other.zip"})
    else:
        reference = reference.model_copy(update={"kind": "report"})
    with pytest.raises(
        ValueError,
        match="checksum"
        if invalid == "checksum"
        else "matching_confirmed_model_reference_required",
    ):
        SaveFailure(receipt, reference)


@pytest.mark.parametrize("commit_id", [None, "version-2"])
def test_generic_save_failure_does_not_confuse_commit_identity_with_content_hash(
    training, commit_id
):
    from gmldf.core.types import WriteReceipt
    from gmldf.model_lifecycle.base import SaveFailure

    result, context = training
    reference = result.model.model_copy(update={"uri": context.artifact_root + "/model.zip"})
    receipt = WriteReceipt(
        output_id="model_bundle",
        destination=reference.uri,
        mode="error_if_exists",
        commit_status="committed",
        commit_id=commit_id,
    )
    failure = SaveFailure(receipt, reference)
    assert failure.reference == reference
    assert failure.receipt.commit_id == commit_id


@pytest.mark.parametrize("raises", [False, True])
def test_local_store_keeps_hash_integrity_checks_local_to_its_publication_receipt(
    training, monkeypatch, raises
):
    from gmldf.core.local_files import WriteFailure
    from gmldf.model_lifecycle import local
    from gmldf.model_lifecycle.base import SaveFailure

    result, context = training
    original = local.publish

    def mismatched_receipt(*args, **kwargs):
        receipt = original(*args, **kwargs).model_copy(update={"commit_id": "sha256:" + "f" * 64})
        if raises:
            raise WriteFailure(receipt)
        return receipt

    monkeypatch.setattr(local, "publish", mismatched_receipt)
    with pytest.raises(SaveFailure) as caught:
        local.save(result, context)
    assert caught.value.receipt.commit_status == "committed"
    assert caught.value.reference is None
    assert len(list(Path(context.artifact_root.removeprefix("file://")).glob("*.gmldf.zip"))) == 1


def test_local_store_saves_spark_metadata_only_with_its_explicit_capability(training):
    from gmldf.model_lifecycle import local
    from gmldf.model_lifecycle.bundles import decode_bundle

    result, context = training
    result = result.model_copy(
        update={
            "predictions": result.predictions.model_copy(
                update={"engine": "spark", "materialization": "table"}
            )
        }
    )
    allowed = context.model_copy(update={"allowed_capabilities": [local.SPARK_SAVE.id]})
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        local.save(result, context)
    local.validate_save(allowed, engine="spark")
    reference = local.save(result, allowed)
    loaded = decode_bundle(artifact_path(reference).read_bytes())
    assert loaded.training_result.predictions.engine == "spark"
    assert loaded.training_result.pipeline.content == result.pipeline.content
    assert loaded.identity == context.identity
