"""Shared storage contracts use fakes; they do not certify a cloud provider."""

import io
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from gmldf.core.config import ConfigError, ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import (
    ObjectBody,
    ObjectCancelled,
    ObjectInfo,
    ObjectSemantics,
    ObjectStoreError,
    connect_store,
    download_object,
    publish_object,
)

URI = "s3://isolated-bucket/data"


class Store:
    semantics = ObjectSemantics(
        connector="s3",
        version_reads=True,
        conditional_reads=True,
        create_if_absent=True,
        overwrite_condition="etag",
    )

    def __init__(self, payload=b"value\n1\n2\n"):
        self.payload = payload
        self.version, self.etag = "v1", "e1"
        self.calls, self.bodies = [], []
        self.changed = False
        self.failure = None

    def stat(self, uri, *, version=None):
        self.calls.append("stat")
        if self.failure == "denied":
            raise FrameworkError("AUTH_FAILED", path="object.location")
        if self.payload is None or version is not None and version != self.version:
            raise FrameworkError("DATA_INVALID", path="object.location")
        return ObjectInfo(uri=uri, size=len(self.payload), version=self.version, etag=self.etag)

    def open(self, info, *, consistency):
        self.calls.append(("open", consistency))
        if self.changed:
            self.version = "v2"
        body = io.BytesIO(self.payload)
        self.bodies.append(body)
        return ObjectBody(info=self.stat(info.uri), body=body)

    def put(self, uri, stream, *, size, if_absent, expected_version, expected_etag):
        self.calls.append(("put", if_absent, expected_version, expected_etag))
        if if_absent and self.payload is not None:
            raise ObjectStoreError("OUTPUT_INCOMPLETE", commit_status="not_committed")
        if expected_etag is not None and expected_etag != self.etag:
            raise ObjectStoreError("DATA_INVALID", commit_status="not_committed")
        if expected_version is not None and expected_version != self.version:
            raise ObjectStoreError("DATA_INVALID", commit_status="not_committed")
        if self.failure == "before":
            raise ObjectStoreError("EXECUTION_FAILED", commit_status="not_committed")
        payload = stream.read(size + 1)
        assert len(payload) == size
        self.payload, self.version, self.etag = payload, "v2", "e2"
        if self.failure == "after":
            raise ObjectStoreError("EXECUTION_FAILED", commit_status="unknown")
        return self.stat(uri)


def context(root, **updates):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=root.as_uri(),
        **updates,
    )


def source(format="csv", **options):
    return SourceSpec(
        id="raw",
        connector="s3",
        location=URI,
        format=format,
        columns={"value": "int64"},
        options={"max_bytes": 1000, "max_rows": 100, **options},
    )


def sink(mode="error_if_exists", **options):
    return OutputSpec(
        id="result",
        dataset="raw",
        connector="s3",
        location=URI,
        format="csv",
        mode=mode,
        options={"max_bytes": 1000, "max_rows": 100, **options},
    )


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_storage_preserves_bytes_format_and_native_identity_without_interpreting_schema(
    tmp_path, format
):
    store, spec = Store(), source(format)
    destination = tmp_path / "payload"
    snapshot = download_object(store, spec, destination, context(tmp_path))
    assert destination.read_bytes() == store.payload and spec.columns == {"value": "int64"}
    assert snapshot.format == format and snapshot.version == "v1" and snapshot.etag == "e1"
    assert snapshot.consistency == "version" and snapshot.content_sha256.startswith("sha256:")
    assert json.loads(snapshot.source_version)["version"] == "v1"
    assert all(body.closed for body in store.bodies)


@pytest.mark.parametrize("option", ["expected_version", "expected_etag"])
def test_stale_read_conditions_reject_before_download(tmp_path, option):
    store = Store()
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        download_object(store, source(**{option: "stale"}), tmp_path / "payload", context(tmp_path))
    assert not store.bodies and not (tmp_path / "payload").exists()


def test_changed_revision_cannot_be_silently_returned_as_the_pinned_snapshot(tmp_path):
    store = Store()
    store.changed = True
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        download_object(store, source(), tmp_path / "payload", context(tmp_path))
    assert store.bodies[0].closed and not (tmp_path / "payload").exists()


@pytest.mark.parametrize("failure,code", [("missing", "DATA_INVALID"), ("denied", "AUTH_FAILED")])
def test_missing_and_denied_sources_have_safe_distinct_failures(tmp_path, failure, code):
    store = Store(None if failure == "missing" else b"data")
    store.failure = failure
    with pytest.raises(FrameworkError, match=code):
        download_object(store, source(), tmp_path / "payload", context(tmp_path))
    assert not (tmp_path / "payload").exists()


def test_size_limit_rejects_before_opening_a_body(tmp_path):
    store = Store()
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        download_object(store, source(max_bytes=1), tmp_path / "payload", context(tmp_path))
    assert not store.bodies


def test_unversioned_reads_require_explicit_acceptance_of_limited_reproducibility(tmp_path):
    store = Store()
    store.version = store.etag = None
    store.semantics = replace(store.semantics, version_reads=False, conditional_reads=False)
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        download_object(store, source(), tmp_path / "denied", context(tmp_path))
    snapshot = download_object(
        store, source(allow_unversioned=True), tmp_path / "payload", context(tmp_path)
    )
    assert snapshot.consistency == "unversioned" and snapshot.version is None


def test_cooperative_stop_closes_owned_stream_and_removes_partial_staging(tmp_path):
    store = Store()
    count = 0

    def cancelled():
        nonlocal count
        count += 1
        return count >= 4

    with pytest.raises(ObjectCancelled):
        download_object(
            store, source(), tmp_path / "payload", context(tmp_path, cancelled=cancelled)
        )
    assert all(body.closed for body in store.bodies) and not (tmp_path / "payload").exists()


def test_expired_deadline_prevents_any_provider_access(tmp_path):
    store = Store()
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        download_object(
            store,
            source(),
            tmp_path / "payload",
            context(tmp_path, deadline=datetime.now(timezone.utc) - timedelta(seconds=1)),
        )
    assert store.calls == []


def test_default_write_uses_atomic_create_and_never_replaces_an_existing_object(tmp_path):
    store = Store()
    original = store.payload
    payload = tmp_path / "payload"
    payload.write_bytes(b"new")
    with pytest.raises(WriteFailure) as caught:
        publish_object(store, payload, sink(), context(tmp_path), row_count=1)
    assert store.payload == original and caught.value.receipt.commit_status == "not_committed"
    assert any(call == ("put", True, None, None) for call in store.calls)


def test_explicit_overwrite_requires_and_honors_the_provider_condition(tmp_path):
    store = Store()
    payload = tmp_path / "payload"
    payload.write_bytes(b"new")
    with pytest.raises(ConfigError):
        publish_object(store, payload, sink("overwrite"), context(tmp_path), row_count=1)
    receipt = publish_object(
        store, payload, sink("overwrite", expected_etag="e1"), context(tmp_path), row_count=1
    )
    assert (
        store.payload == b"new"
        and receipt.commit_status == "committed"
        and receipt.commit_id == "v2"
    )
    assert receipt.row_count == 1 and receipt.retry_safety == "never"
    payload.write_bytes(b"changed")
    with pytest.raises(WriteFailure) as caught:
        publish_object(
            store, payload, sink("overwrite", expected_etag="e1"), context(tmp_path), row_count=1
        )
    assert caught.value.receipt.commit_status == "not_committed" and store.payload == b"new"


@pytest.mark.parametrize("mode", ["append", "upsert"])
def test_nontransactional_object_append_and_upsert_are_not_implied(tmp_path, mode):
    store = Store()
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        publish_object(store, tmp_path / "unused", sink(mode), context(tmp_path), row_count=1)
    assert store.calls == []


@pytest.mark.parametrize("failure,status", [("before", "not_committed"), ("after", "unknown")])
def test_interrupted_uploads_preserve_commit_uncertainty_and_do_not_retry(
    tmp_path, failure, status
):
    store = Store(None)
    store.failure = failure
    payload = tmp_path / "payload"
    payload.write_bytes(b"first")
    with pytest.raises(WriteFailure) as caught:
        publish_object(store, payload, sink(), context(tmp_path), row_count=1)
    assert caught.value.receipt.commit_status == status
    assert sum(isinstance(call, tuple) and call[0] == "put" for call in store.calls) == 1
    if status == "unknown":
        store.failure = None
        payload.write_bytes(b"different")
        with pytest.raises(WriteFailure):
            publish_object(store, payload, sink(), context(tmp_path), row_count=1)
        assert store.payload == b"first"


def test_credentials_resolve_only_on_explicit_connection_and_remain_private(tmp_path):
    calls = []
    connection = ConnectionSpec(options={"region": "test"}, credential_refs={"token": "access"})
    ctx = context(tmp_path, credential_resolver=lambda name: calls.append(name) or "private-value")
    assert calls == []

    def factory(options, credentials, *, timeout_seconds):
        assert credentials["token"].reveal() == "private-value"
        assert "private-value" not in repr(credentials)
        assert timeout_seconds > 0
        return Store()

    assert isinstance(connect_store(factory, connection, ctx, timeout_seconds=10.0), Store)
    assert calls == ["access"]


@pytest.mark.parametrize(
    "timeout",
    [float("nan"), float("inf"), 10**1000, 0, True],
    ids=["nan", "inf", "overflow", "zero", "bool"],
)
def test_connection_timeout_is_finite_and_validated_before_credentials_or_factory(
    tmp_path, timeout
):
    calls = []
    with pytest.raises(ConfigError):
        connect_store(
            lambda *args, **kwargs: calls.append("factory"),
            ConnectionSpec(),
            context(tmp_path),
            timeout_seconds=timeout,
        )
    assert calls == []


def test_read_options_validate_unsupported_pinning_without_provider_access(tmp_path):
    from gmldf.data_io.object_store import read_options

    semantics = replace(Store.semantics, version_reads=False)
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        read_options(source(expected_version="v1"), semantics)


@pytest.mark.parametrize("failure", ["invalid_status", "missing_info", "wrong_size"])
def test_malformed_failure_evidence_never_loses_the_unknown_commit_receipt(tmp_path, failure):
    class Malformed(Store):
        def put(self, *args, **kwargs):
            error = ObjectStoreError("EXECUTION_FAILED", commit_status="unknown")
            if failure == "invalid_status":
                error.commit_status = "invalid"
            else:
                error.commit_status = "committed"
                if failure == "wrong_size":
                    error.info = ObjectInfo(uri=URI, size=999, version="v2")
            raise error

    payload = tmp_path / "payload"
    payload.write_bytes(b"new")
    with pytest.raises(WriteFailure) as caught:
        publish_object(Malformed(None), payload, sink(), context(tmp_path), row_count=1)
    assert (
        caught.value.receipt.commit_status == "unknown" and caught.value.receipt.row_count is None
    )


@pytest.mark.parametrize("body", [b"short", b"larger-than-metadata"])
def test_short_and_changed_content_streams_leave_no_successful_staging_file(tmp_path, body):
    class Changed(Store):
        def open(self, info, *, consistency):
            stream = io.BytesIO(body)
            self.bodies.append(stream)
            return ObjectBody(info=info, body=stream)

    store = Changed(b"original")
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        download_object(store, source(), tmp_path / "payload", context(tmp_path))
    assert store.bodies[0].closed and not (tmp_path / "payload").exists()


def test_existing_local_staging_file_is_never_removed_or_replaced(tmp_path):
    path = tmp_path / "payload"
    path.write_bytes(b"existing")
    with pytest.raises(FrameworkError):
        download_object(Store(), source(), path, context(tmp_path))
    assert path.read_bytes() == b"existing"


def test_native_snapshot_metadata_is_compatible_with_fingerprinted_run_events(tmp_path):
    import hashlib

    from gmldf.core.events import RunEvents

    snapshot = download_object(Store(), source(), tmp_path / "payload", context(tmp_path))
    events = []
    emitted = RunEvents(
        context(tmp_path, event_recorder=events.append), engine="pandas", profile="local"
    ).emit("source_0", "succeeded", dataset_versions={"raw": snapshot.source_version})
    assert (
        emitted.dataset_versions["raw"]
        == "sha256:" + hashlib.sha256(snapshot.source_version.encode()).hexdigest()
    )
    assert "s3://" not in emitted.model_dump_json()


def test_known_committed_upload_failure_retains_its_confirmed_receipt(tmp_path):
    class LateFailure(Store):
        def put(self, *args, **kwargs):
            info = super().put(*args, **kwargs)
            raise ObjectStoreError("EXECUTION_FAILED", commit_status="committed", info=info)

    payload = tmp_path / "payload"
    payload.write_bytes(b"accepted")
    store = LateFailure(None)
    with pytest.raises(WriteFailure) as caught:
        publish_object(store, payload, sink(), context(tmp_path), row_count=1)
    assert caught.value.receipt.commit_status == "committed"
    assert caught.value.receipt.commit_id == "v2" and caught.value.receipt.row_count == 1
    assert store.payload == b"accepted"


def test_expected_content_checksum_rejects_corrupt_source_and_cleans_staging(tmp_path):
    store = Store()
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        download_object(
            store,
            source(expected_sha256="sha256:" + "0" * 64),
            tmp_path / "payload",
            context(tmp_path),
        )
    assert store.bodies[0].closed and not (tmp_path / "payload").exists()


def test_interrupted_read_never_returns_partial_data_or_external_error_text(tmp_path):
    class Broken(io.BytesIO):
        def read(self, size):
            raise RuntimeError("PRIVATE-SDK-DETAIL")

    class Failing(Store):
        def open(self, info, *, consistency):
            body = Broken(self.payload)
            self.bodies.append(body)
            return ObjectBody(info, body)

    store = Failing()
    with pytest.raises(FrameworkError) as caught:
        download_object(store, source(), tmp_path / "payload", context(tmp_path))
    assert "PRIVATE-SDK-DETAIL" not in str(caught.value)
    assert store.bodies[0].closed and not (tmp_path / "payload").exists()


def test_invalid_format_and_unbounded_options_reject_before_provider_access(tmp_path):
    store = Store()
    for invalid in [
        source().model_copy(update={"format": None}),
        source().model_copy(update={"options": {}}),
    ]:
        with pytest.raises(ConfigError):
            download_object(store, invalid, tmp_path / "payload", context(tmp_path))
    assert store.calls == []


def test_connection_failures_redact_resolved_credential_values(tmp_path):
    connection = ConnectionSpec(credential_refs={"token": "access"})

    def broken(options, credentials, *, timeout_seconds):
        raise RuntimeError(credentials["token"].reveal())

    with pytest.raises(FrameworkError, match="AUTH_FAILED") as caught:
        connect_store(
            broken,
            connection,
            context(tmp_path, credential_resolver=lambda name: "PRIVATE-CREDENTIAL"),
            timeout_seconds=10.0,
        )
    assert "PRIVATE-CREDENTIAL" not in str(caught.value)
    assert "PRIVATE-CREDENTIAL" not in caught.value.error.model_dump_json()


def test_cancellation_during_credential_resolution_prevents_client_creation(tmp_path):
    stopped = False
    calls = []

    def resolve(name):
        nonlocal stopped
        stopped = True
        return "private-value"

    with pytest.raises(ObjectCancelled):
        connect_store(
            lambda *args, **kwargs: calls.append("client"),
            ConnectionSpec(credential_refs={"token": "access"}),
            context(tmp_path, credential_resolver=resolve, cancelled=lambda: stopped),
            timeout_seconds=10.0,
        )
    assert calls == []
