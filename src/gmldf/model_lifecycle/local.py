"""Immutable atomic model bundles on the caller's local filesystem."""

from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import TypeAdapter

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, ModelSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import WriteFailure, local_path, publish
from gmldf.core.types import ArtifactRef, RunContext, SafeURI, TrainingResult
from gmldf.model_lifecycle.base import SaveFailure
from gmldf.model_lifecycle.bundles import BundleManifest, checksum, encode_bundle
from gmldf.model_lifecycle.profiles import LOCAL_PREDICT
from gmldf.model_lifecycle.trust import LOCAL_LOAD

if TYPE_CHECKING:
    from gmldf.model_lifecycle.predictor import Predictor

LOCAL_SAVE = Capability(
    id="local_model_bundle_save",
    operation="save",
    engine="pandas",
    profile="local",
    status="verified",
)

SPARK_SAVE = LOCAL_SAVE.model_copy(
    update={"id": "local_spark_model_bundle_save", "engine": "spark"}
)

capabilities = (LOCAL_SAVE, SPARK_SAVE, LOCAL_LOAD, LOCAL_PREDICT)


def validate_load(model: ModelSpec, context: RunContext) -> None:
    try:
        uri = TypeAdapter(SafeURI).validate_python(model.uri, strict=True)
    except (ValueError, TypeError, AttributeError) as cause:
        raise ConfigError("model.uri", "absolute_credential_free_uri_required") from cause
    registry = CapabilityRegistry([LOCAL_LOAD, LOCAL_PREDICT])
    for operation in ("load", "predict"):
        registry.require(
            CapabilityRequest(operation=operation, engine="pandas", profile="local"),
            allowed=context.allowed_capabilities,
            path="model.uri",
        )
    if urlsplit(uri).scheme != "file":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.uri")
    if not context.trusted_artifact_roots:
        raise FrameworkError("POLICY_DENIED", path="trusted_artifact_roots")


def _prepare_save(context: RunContext, engine: str):
    CapabilityRegistry([LOCAL_SAVE, SPARK_SAVE]).require(
        CapabilityRequest(operation="save", engine=engine, profile="local"),
        allowed=context.allowed_capabilities,
        path="model.bundle",
    )
    if urlsplit(context.artifact_root).scheme != "file":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="artifact_root")
    return local_path(context.artifact_root, "artifact_root")


def validate_save(context: RunContext, *, engine: str = "pandas") -> None:
    _prepare_save(context, engine)


def save(result: TrainingResult, context: RunContext) -> ArtifactRef:
    root = _prepare_save(context, result.predictions.engine)
    version = uuid4().hex
    content = encode_bundle(result, context.identity, bundle_version=version)
    expected_checksum = checksum(content)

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
    except WriteFailure as cause:
        reference = None
        if (
            cause.receipt.commit_status == "committed"
            and cause.receipt.commit_id == expected_checksum
        ):
            reference = ArtifactRef(
                uri=cause.receipt.destination,
                version=version,
                kind="model",
                checksum=expected_checksum,
                producing_run_id=context.identity.run_id,
            )
        raise SaveFailure(cause.receipt, reference) from cause
    except OSError as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause
    if receipt.commit_id != expected_checksum:
        raise SaveFailure(receipt)
    return ArtifactRef(
        uri=receipt.destination,
        version=version,
        kind="model",
        checksum=receipt.commit_id,
        producing_run_id=context.identity.run_id,
    )


def read_bundle(reference: ArtifactRef, context: RunContext) -> BundleManifest:
    from gmldf.model_lifecycle.bundles import decode_bundle
    from gmldf.model_lifecycle.trust import read_artifact

    manifest = decode_bundle(read_artifact(reference, context))
    if (
        manifest.bundle_version != reference.version
        or manifest.identity.run_id != reference.producing_run_id
    ):
        raise FrameworkError("DATA_INVALID", path="model.bundle.identity")
    return manifest


def resolve(uri: str, context: RunContext) -> ArtifactRef:
    from gmldf.model_lifecycle.bundles import decode_bundle
    from gmldf.model_lifecycle.trust import read_uri

    try:
        content = read_uri(uri, context)
        manifest = decode_bundle(content)
        return ArtifactRef(
            uri=uri,
            version=manifest.bundle_version,
            kind="model",
            checksum=checksum(content),
            producing_run_id=manifest.identity.run_id,
        )
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause


def load(reference: ArtifactRef, context: RunContext) -> "Predictor":
    from pydantic import ValidationError

    from gmldf.model_lifecycle.predictor import LOCAL_PREDICT, Predictor
    from gmldf.model_lifecycle.serializers import load_native

    try:
        context = RunContext.model_validate_json(context.model_dump_json())
    except (ValidationError, ValueError, TypeError, AttributeError) as cause:
        raise FrameworkError("DATA_INVALID", path="context") from cause
    CapabilityRegistry([LOCAL_PREDICT]).require(
        CapabilityRequest(operation="predict", engine="pandas", profile="local"),
        allowed=context.allowed_capabilities,
        path="model.predict",
    )
    native, result = load_native(reference, context)
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    predictor_type = Predictor
    if result.pipeline.task == "classification":
        from gmldf.model_lifecycle.classifiers import ClassifierPredictor

        predictor_type = ClassifierPredictor
    elif result.pipeline.task == "regression":
        from gmldf.model_lifecycle.regressors import RegressorPredictor

        predictor_type = RegressorPredictor
    elif result.pipeline.task == "clustering":
        from gmldf.model_lifecycle.clusters import ClusterPredictor

        predictor_type = ClusterPredictor
    return predictor_type(
        model=result.model,
        feature_signature=tuple(result.feature_signature),
        fit=fit,
        _native=native,
    )
