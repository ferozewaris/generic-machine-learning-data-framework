"""Explicit framework-bundle registration and immutable MLflow model resolution."""

import re
from dataclasses import replace
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from gmldf.automl.workers import TrainingBudget, run_in_worker
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, ModelSpec, Spec, Text
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import WriteFailure, local_path, publish
from gmldf.core.types import ArtifactRef, Checksum, Manifest, Name, SafeURI
from gmldf.model_lifecycle import local
from gmldf.model_lifecycle.bundles import checksum, decode_bundle
from gmldf.model_lifecycle.mlflow_tracking import worker_client
from gmldf.model_lifecycle.trust import MAX_ARTIFACT_BYTES, read_artifact

NAME = r"[A-Za-z][A-Za-z0-9_.-]{0,127}"
MODEL_URI = re.compile(rf"models:/({NAME})(?:@({NAME})|/([1-9][0-9]*))")
REGISTRY_LOAD = local.LOCAL_LOAD.model_copy(
    update={
        "dependencies": {"mlflow-skinny": "3.18.0"},
        "install_extra": "mlflow",
    }
)
REGISTER = Capability(
    id="mlflow_model_register",
    operation="register",
    engine="pandas",
    profile="local",
    status="verified",
    dependencies={"mlflow-skinny": "3.18.0"},
    install_extra="mlflow",
)


class RegistrySpec(Spec):
    uri: SafeURI
    cache_root: SafeURI
    trusted_models: Annotated[list[Text], Field(min_length=1)]
    timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 30.0
    max_artifact_bytes: Annotated[int, Field(ge=1, le=MAX_ARTIFACT_BYTES)] = 256 * 1024 * 1024

    @model_validator(mode="after")
    def explicit_registry(self):
        if urlsplit(self.uri).scheme not in {"http", "https"}:
            raise ValueError("http_registry_required")
        if urlsplit(self.cache_root).scheme != "file":
            raise ValueError("local_registry_cache_required")
        if len(set(self.trusted_models)) != len(self.trusted_models) or any(
            re.fullmatch(NAME, name) is None for name in self.trusted_models
        ):
            raise ValueError("unique_explicit_registry_names_required")
        return self


def parse_model_uri(uri):
    match = MODEL_URI.fullmatch(uri) if type(uri) is str else None
    if match is None:
        raise ConfigError("model.uri", "explicit_model_alias_or_immutable_version_required")
    return match.groups()


class RegistryVersion(Manifest):
    name: Annotated[str, Field(pattern=rf"^{NAME}$")]
    version: Annotated[str, Field(pattern=r"^[1-9][0-9]*$")]
    source_run_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    bundle_version: Text
    checksum: Checksum
    producing_run_id: Name

    @property
    def artifact_path(self):
        return f"gmldf/{self.checksum.removeprefix('sha256:')}.gmldf.zip"

    @property
    def reference(self):
        return ArtifactRef(
            uri=f"models:/{self.name}/{self.version}",
            version=self.version,
            kind="model",
            checksum=self.checksum,
            producing_run_id=self.producing_run_id,
        )


class MLflowRegistry:
    capabilities = (REGISTRY_LOAD, local.LOCAL_PREDICT)
    registration_capabilities = (REGISTER,)

    def __init__(self, spec: RegistrySpec):
        self.spec = RegistrySpec.model_validate(spec.model_dump())

    def _name(self, name):
        if name not in self.spec.trusted_models:
            raise FrameworkError("POLICY_DENIED", path="registry.trusted_models")

    def validate_load(self, model: ModelSpec, context):
        name, _, _ = parse_model_uri(model.uri)
        self._name(name)
        for operation in ("load", "predict"):
            CapabilityRegistry(self.capabilities).require(
                CapabilityRequest(operation=operation, engine="pandas", profile="local"),
                allowed=context.allowed_capabilities,
                path="model.registry",
            )
        root = local_path(self.spec.cache_root, "registry.cache_root").resolve()
        if not any(
            urlsplit(uri).scheme == "file"
            and root.is_relative_to(local_path(uri, "trusted_artifact_roots").resolve())
            for uri in context.trusted_artifact_roots
        ):
            raise FrameworkError("POLICY_DENIED", path="registry.cache_root")
        return root

    def resolve(self, uri, context):
        self.validate_load(ModelSpec(uri=uri), context)
        return run_in_worker(
            _resolve, self.spec, uri, budget=TrainingBudget(context, self.spec.timeout_seconds)
        ).reference

    def load(self, reference, context):
        reference = ArtifactRef.model_validate_json(reference.model_dump_json())
        root = self.validate_load(ModelSpec(uri=reference.uri), context)
        name, alias, version = parse_model_uri(reference.uri)
        if alias is not None or version != reference.version or reference.kind != "model":
            raise FrameworkError("DATA_INVALID", path="model.registry")
        content, entry = run_in_worker(
            _download,
            self.spec,
            reference,
            budget=TrainingBudget(context, self.spec.timeout_seconds),
        )
        manifest = decode_bundle(content)
        if (
            manifest.bundle_version != entry.bundle_version
            or manifest.identity.run_id != reference.producing_run_id
        ):
            raise FrameworkError("DATA_INVALID", path="model.registry")
        root.mkdir(parents=True, exist_ok=True)
        destination = root / f"{reference.checksum.removeprefix('sha256:')}.gmldf.zip"
        cached = reference.model_copy(
            update={"uri": destination.as_uri(), "version": entry.bundle_version}
        )
        if not destination.exists():
            try:
                publish(
                    destination,
                    output_id="registry_cache",
                    writer=lambda path: path.write_bytes(content),
                )
            except WriteFailure:
                # Another loader may publish identical content; verify it before reuse.
                read_artifact(cached, context)
        read_artifact(cached, context)
        return replace(local.load(cached, context), model=reference)

    def register(self, name, reference, *, parent_run_id, context):
        self._name(name)
        CapabilityRegistry(self.registration_capabilities).require(
            CapabilityRequest(operation="register", engine="pandas", profile="local"),
            allowed=context.allowed_capabilities,
            path="registry.register",
        )
        reference = ArtifactRef.model_validate_json(reference.model_dump_json())
        content = read_artifact(reference, context)
        manifest = decode_bundle(content)
        if (
            manifest.bundle_version != reference.version
            or manifest.identity.run_id != reference.producing_run_id
            or len(content) > self.spec.max_artifact_bytes
            or re.fullmatch(r"[0-9a-f]{32}", parent_run_id) is None
        ):
            raise FrameworkError("DATA_INVALID", path="registry.register")
        return run_in_worker(
            _register,
            self.spec,
            name,
            reference,
            content,
            parent_run_id,
            budget=TrainingBudget(context, self.spec.timeout_seconds),
        ).reference


def _entry(client, version):
    try:
        if version.status != "READY":
            raise ValueError("ready_version_required")
        tags = version.tags
        entry = RegistryVersion(
            name=version.name,
            version=version.version,
            source_run_id=version.run_id,
            checksum=tags["gmldf.checksum"],
            bundle_version=tags["gmldf.bundle_version"],
            producing_run_id=tags["gmldf.producing_run_id"],
        )
        root = client.get_run(entry.source_run_id).info.artifact_uri.rstrip("/")
        if version.source not in {
            f"runs:/{entry.source_run_id}/{entry.artifact_path}",
            f"{root}/{entry.artifact_path}",
        }:
            raise ValueError("matching_registered_bundle_source_required")
        return entry
    except (AttributeError, KeyError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.registry") from cause


def _resolve(spec, uri):
    name, alias, version = parse_model_uri(uri)
    client = worker_client(spec)
    actual = (
        client.get_model_version_by_alias(name, alias)
        if alias
        else client.get_model_version(name, version)
    )
    entry = _entry(client, actual)
    if entry.name != name or version is not None and entry.version != version:
        raise FrameworkError("DATA_INVALID", path="model.registry")
    return entry


def _register(spec, name, reference, content, parent_run_id):
    from mlflow.exceptions import MlflowException

    client = worker_client(spec)
    if client.get_run(parent_run_id).data.tags.get("gmldf.run_id") != reference.producing_run_id:
        raise FrameworkError("DATA_INVALID", path="registry.parent_run_id")
    try:
        client.create_registered_model(name)
    except MlflowException as cause:
        if cause.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    path = Path.cwd() / f"{reference.checksum.removeprefix('sha256:')}.gmldf.zip"
    path.write_bytes(content)
    client.log_artifact(parent_run_id, str(path), artifact_path="gmldf")
    created = client.create_model_version(
        name,
        source=f"runs:/{parent_run_id}/gmldf/{path.name}",
        run_id=parent_run_id,
        tags={
            "gmldf.checksum": reference.checksum,
            "gmldf.bundle_version": reference.version,
            "gmldf.producing_run_id": reference.producing_run_id,
        },
        await_creation_for=0,
    )
    return _entry(client, created)


def _download(spec, reference):
    import os
    import resource
    import stat

    name, alias, version = parse_model_uri(reference.uri)
    if alias is not None or version != reference.version:
        raise FrameworkError("DATA_INVALID", path="model.registry")
    client = worker_client(spec)
    entry = _entry(client, client.get_model_version(name, version))
    if entry.reference != reference:
        raise FrameworkError("DATA_INVALID", path="model.registry")
    files = [
        f
        for f in client.list_artifacts(entry.source_run_id, "gmldf")
        if f.path == entry.artifact_path
    ]
    if (
        len(files) != 1
        or files[0].is_dir
        or type(files[0].file_size) is not int
        or not 0 < files[0].file_size <= spec.max_artifact_bytes
    ):
        raise FrameworkError("RESOURCE_LIMIT", path="registry.max_artifact_bytes")
    directory = Path.cwd() / "download"
    directory.mkdir(mode=0o700)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    limit = (
        spec.max_artifact_bytes
        if hard == resource.RLIM_INFINITY
        else min(hard, spec.max_artifact_bytes)
    )
    try:
        # The OS also bounds changed-content downloads, not only their size metadata.
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
        downloaded = Path(
            client.download_artifacts(entry.source_run_id, entry.artifact_path, str(directory))
        )
        if not downloaded.resolve().is_relative_to(directory.resolve()) or downloaded.is_symlink():
            raise FrameworkError("DATA_INVALID", path="model.registry")
        descriptor = os.open(downloaded, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= spec.max_artifact_bytes:
                raise FrameworkError("RESOURCE_LIMIT", path="registry.max_artifact_bytes")
            content = stream.read(spec.max_artifact_bytes + 1)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    if len(content) > spec.max_artifact_bytes:
        raise FrameworkError("RESOURCE_LIMIT", path="registry.max_artifact_bytes")
    if checksum(content) != reference.checksum:
        raise FrameworkError("DATA_INVALID", path="model.checksum")
    return content, entry
