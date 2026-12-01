"""Opaque bounded model-bundle publication; local transport checks are not live S3 evidence."""

import hashlib

import pytest
from test_object_store import context

from gmldf.core.config import ConnectionSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import ObjectInfo, ObjectStoreError

URI = "s3://approved-bucket/run/model.gmldf"
CONTENT = b"opaque-model-bundle"


def reference():
    return ArtifactRef(
        uri="file:///approved/model.gmldf",
        version="version",
        kind="model",
        checksum="sha256:" + hashlib.sha256(CONTENT).hexdigest(),
        producing_run_id="run",
    )


class Store:
    def __init__(self, error=None, close_error=False):
        self.error, self.close_error = error, close_error
        self.payload, self.closed, self.conditions = None, False, None

    def put(self, uri, stream, **conditions):
        self.payload, self.conditions = stream.read(), conditions
        if self.error:
            raise self.error
        return ObjectInfo(uri=uri, size=len(self.payload), version="s3-version", etag='"etag"')

    def close(self):
        self.closed = True
        if self.close_error:
            raise RuntimeError("cleanup failed")


def test_opaque_copy_preserves_bytes_and_uses_atomic_absence(tmp_path):
    from gmldf.data_io.s3_artifacts import publish_artifact

    store = Store()
    receipt = publish_artifact(
        lambda *args, **kwargs: store,
        ConnectionSpec(),
        reference(),
        CONTENT,
        URI,
        context(tmp_path),
        max_bytes=1000,
    )
    assert store.payload == CONTENT and store.closed
    assert store.conditions == {
        "size": len(CONTENT),
        "if_absent": True,
        "expected_version": None,
        "expected_etag": None,
    }
    assert (
        receipt.commit_status == "committed"
        and receipt.commit_id == "s3-version"
        and receipt.source_version == "version"
    )
    assert receipt.retry_safety == "never"


@pytest.mark.parametrize(
    "error,close_error,expected",
    [
        (ObjectStoreError("OUTPUT_INCOMPLETE", commit_status="unknown"), False, "unknown"),
        (None, True, "committed"),
    ],
)
def test_copy_failure_keeps_remote_commit_state(tmp_path, error, close_error, expected):
    from gmldf.data_io.s3_artifacts import publish_artifact

    store = Store(error, close_error)
    with pytest.raises(WriteFailure) as failure:
        publish_artifact(
            lambda *args, **kwargs: store,
            ConnectionSpec(),
            reference(),
            CONTENT,
            URI,
            context(tmp_path),
            max_bytes=1000,
        )
    assert failure.value.receipt.commit_status == expected and store.closed


def test_checksum_and_byte_limit_reject_before_identity_or_client(tmp_path):
    from gmldf.data_io.s3_artifacts import publish_artifact

    def forbidden(*args, **kwargs):
        pytest.fail("invalid artifact reached client")

    for payload, maximum in [(b"changed", 1000), (CONTENT, 1)]:
        with pytest.raises(FrameworkError):
            publish_artifact(
                forbidden,
                ConnectionSpec(),
                reference(),
                payload,
                URI,
                context(tmp_path),
                max_bytes=maximum,
            )


def test_public_artifact_publisher_remains_guarded_until_live_evidence(tmp_path):
    from gmldf.data_io.s3_artifacts import S3ArtifactPublisher

    publisher = S3ArtifactPublisher()
    with pytest.raises(FrameworkError) as error:
        publisher.publish(
            ConnectionSpec(), reference(), CONTENT, URI, context(tmp_path), max_bytes=1000
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_native_sdk_put_uses_single_absence_condition_without_staging(tmp_path):
    import boto3
    from botocore.config import Config
    from botocore.stub import ANY, Stubber

    from gmldf.data_io.s3 import S3Store
    from gmldf.data_io.s3_artifacts import publish_artifact

    client = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(connect_timeout=30, read_timeout=30, retries={"total_max_attempts": 1}),
    )
    with Stubber(client) as stub:
        stub.add_response(
            "put_object",
            {"ETag": '"etag"', "VersionId": "native-v1"},
            {
                "Bucket": "approved-bucket",
                "Key": "run/model.gmldf",
                "Body": ANY,
                "ContentLength": len(CONTENT),
                "IfNoneMatch": "*",
            },
        )
        result = publish_artifact(
            lambda *args, **kwargs: S3Store(client, owned=True),
            ConnectionSpec(),
            reference(),
            CONTENT,
            URI,
            context(tmp_path),
            max_bytes=1000,
        )
        assert result.commit_id == "native-v1" and result.commit_status == "committed"
        stub.assert_no_pending_responses()
