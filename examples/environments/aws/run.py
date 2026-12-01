"""Invoke in an existing AWS host and explicitly copy native model bundles to S3."""

from pathlib import Path
from uuid import UUID

from gmldf import HostContext, run
from gmldf.core.config import ConnectionSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext
from gmldf.data_io.s3 import parse_s3_uri
from gmldf.data_io.s3_artifacts import S3ArtifactPublisher
from gmldf.model_lifecycle.trust import LOCAL_LOAD, read_artifact


def run_workflow(config, *, run_id, output_dir):
    return run(config, context=HostContext(run_id=run_id, output_dir=output_dir))


def publish_models(result, *, output_dir, prefix, region, max_bytes):
    if result.status != "succeeded":
        raise FrameworkError("DATA_INVALID", path="run.status")
    models = [reference for reference in result.artifacts if reference.kind == "model"]
    if not models:
        return
    parse_s3_uri(prefix.rstrip("/") + "/probe.gmldf")
    publisher = S3ArtifactPublisher()
    root = (Path(output_dir) / result.identity.run_id).resolve().as_uri()
    context = RunContext(
        identity=result.identity,
        artifact_root=root,
        trusted_artifact_roots=[root],
        allowed_capabilities=[LOCAL_LOAD.id, *[cap.id for cap in publisher.capabilities]],
    )
    publisher.validate(context)
    for reference in models:
        try:
            version = UUID(reference.version).hex
        except (ValueError, TypeError) as cause:
            raise FrameworkError("DATA_INVALID", path="artifact.version") from cause
        content = read_artifact(reference, context)
        destination = prefix.rstrip("/") + "/" + result.identity.run_id + "/" + version + ".gmldf"
        yield publisher.publish(
            ConnectionSpec(options={"region_name": region}),
            reference,
            content,
            destination,
            context,
            max_bytes=max_bytes,
        )
