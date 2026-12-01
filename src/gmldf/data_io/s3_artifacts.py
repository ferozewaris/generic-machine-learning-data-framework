"""Explicit bounded opaque model-bundle copies; no remote loading or deserialization."""

import hashlib
from io import BytesIO

from gmldf.core.artifact_limits import MAX_ARTIFACT_BYTES
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import ArtifactRef, WriteReceipt
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import ObjectInfo, ObjectStoreError, check_context, connect_store
from gmldf.data_io.s3 import SDK_DEPENDENCIES, make_store, parse_s3_uri, validate_connection


def publish_artifact(factory, connection, reference, content, destination, context, *, max_bytes):
    parse_s3_uri(destination)
    validate_connection(connection)
    check_context(context)
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_ARTIFACT_BYTES:
        raise FrameworkError("RESOURCE_LIMIT", path="artifact.max_bytes")
    if type(content) is not bytes or len(content) > max_bytes:
        raise FrameworkError("RESOURCE_LIMIT", path="artifact.max_bytes")
    try:
        reference = ArtifactRef.model_validate_json(reference.model_dump_json())
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="artifact.reference") from cause
    if (
        reference.kind != "model"
        or "sha256:" + hashlib.sha256(content).hexdigest() != reference.checksum
    ):
        raise FrameworkError("DATA_INVALID", path="artifact.checksum")
    receipt = WriteReceipt(
        output_id="model_bundle",
        destination=destination,
        mode="error_if_exists",
        commit_status="not_committed",
        source_version=reference.version,
    )
    try:
        store = connect_store(factory, connection, context, timeout_seconds=30)
        try:
            check_context(context)
            receipt = receipt.model_copy(update={"commit_status": "unknown"})
            try:
                with BytesIO(content) as stream:
                    info = store.put(
                        destination,
                        stream,
                        size=len(content),
                        if_absent=True,
                        expected_version=None,
                        expected_etag=None,
                    )
            except ObjectStoreError as cause:
                receipt = receipt.model_copy(update={"commit_status": cause.commit_status})
                raise
            info = ObjectInfo.model_validate_json(info.model_dump_json())
            if info.uri != destination or info.size != len(content):
                raise FrameworkError("DATA_INVALID", path="artifact.commit_metadata")
            receipt = receipt.model_copy(
                update={"commit_status": "committed", "commit_id": info.version or info.etag}
            )
            check_context(context)
        finally:
            store.close()
        return receipt
    except Exception as cause:
        failure = WriteFailure(receipt)
        FrameworkError.__init__(
            failure,
            public_error(cause).code,
            path="artifact.publish",
            retry_safety=receipt.retry_safety,
        )
        raise failure from cause


class S3ArtifactPublisher:
    capabilities = (
        Capability(
            id="s3_model_bundle_publish",
            operation="publish_artifact",
            engine="pandas",
            profile="local",
            connector="s3",
            mode="error_if_exists",
            status="planned",
            dependencies=SDK_DEPENDENCIES,
            install_extra="s3",
        ),
    )

    def validate(self, context):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="publish_artifact",
                engine="pandas",
                profile="local",
                connector="s3",
                mode="error_if_exists",
            ),
            allowed=context.allowed_capabilities,
            path="artifact.publish",
        )

    def publish(self, connection, reference, content, destination, context, *, max_bytes):
        self.validate(context)
        return publish_artifact(
            make_store, connection, reference, content, destination, context, max_bytes=max_bytes
        )
