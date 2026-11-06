"""Immutable atomic model bundles on the caller's local filesystem."""

from urllib.parse import urlsplit
from uuid import uuid4

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import local_path, publish
from gmldf.core.types import ArtifactRef, RunContext, TrainingResult
from gmldf.model_lifecycle.bundles import checksum, encode_bundle

LOCAL_SAVE = Capability(
    id="local_model_bundle_save",
    operation="save",
    engine="pandas",
    profile="local",
    status="verified",
)


def save(result: TrainingResult, context: RunContext) -> ArtifactRef:
    CapabilityRegistry([LOCAL_SAVE]).require(
        CapabilityRequest(operation="save", engine=result.predictions.engine, profile="local"),
        allowed=context.allowed_capabilities,
        path="model.bundle",
    )
    if urlsplit(context.artifact_root).scheme != "file":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="artifact_root")
    version = uuid4().hex
    content = encode_bundle(result, context.identity, bundle_version=version)
    expected_checksum = checksum(content)
    root = local_path(context.artifact_root, "artifact_root")

    def write(path):
        path.write_bytes(content)
        with path.open("rb") as stream:
            import hashlib

            written = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        if written != expected_checksum:
            raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle")

    try:
        root.mkdir(parents=True, exist_ok=True)
        receipt = publish(root / f"{version}.gmldf.zip", output_id="model_bundle", writer=write)
    except OSError as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
    return ArtifactRef(
        uri=receipt.destination,
        version=version,
        kind="model",
        checksum=receipt.commit_id,
        producing_run_id=context.identity.run_id,
    )


def read_bundle(reference: ArtifactRef, context: RunContext):
    from gmldf.model_lifecycle.bundles import decode_bundle
    from gmldf.model_lifecycle.trust import read_artifact

    manifest = decode_bundle(read_artifact(reference, context))
    if (
        manifest.bundle_version != reference.version
        or manifest.identity.run_id != reference.producing_run_id
    ):
        raise FrameworkError("DATA_INVALID", path="model.bundle.identity")
    return manifest
