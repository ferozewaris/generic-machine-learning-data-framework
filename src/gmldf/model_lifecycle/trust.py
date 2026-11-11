"""Approved local artifact reads, pinned beneath roots without following links."""

import errno
import os
import stat
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import local_path
from gmldf.core.types import ArtifactRef, RunContext, SafeURI
from gmldf.model_lifecycle.bundles import MAX_METADATA_BYTES, MAX_PIPELINE_BYTES, checksum

MAX_ARTIFACT_BYTES = MAX_PIPELINE_BYTES + 3 * MAX_METADATA_BYTES + 4096
LOCAL_LOAD = Capability(
    id="local_model_bundle_load",
    operation="load",
    engine="pandas",
    profile="local",
    status="verified",
)


def _prepare_read(context: RunContext) -> RunContext:
    try:
        context = RunContext.model_validate_json(context.model_dump_json(warnings=False))
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.uri") from cause
    CapabilityRegistry([LOCAL_LOAD]).require(
        CapabilityRequest(operation="load", engine="pandas", profile="local"),
        allowed=context.allowed_capabilities,
        path="model.bundle",
    )
    return context


def read_artifact(reference: ArtifactRef, context: RunContext) -> bytes:
    context = _prepare_read(context)
    try:
        reference = ArtifactRef.model_validate_json(reference.model_dump_json(warnings=False))
        if reference.kind != "model":
            raise FrameworkError("DATA_INVALID", path="model.kind")
        content = _read_uri(reference.uri, context)
        if checksum(content) != reference.checksum:
            raise FrameworkError("DATA_INVALID", path="model.checksum")
        return content
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.uri") from cause


def read_uri(uri: str, context: RunContext) -> bytes:
    """Read bounded approved bytes for metadata resolution; does not approve native loading."""
    context = _prepare_read(context)
    try:
        uri = TypeAdapter(SafeURI).validate_python(uri, strict=True)
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except (TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.uri") from cause
    return _read_uri(uri, context)


def _read_uri(uri: str, context: RunContext) -> bytes:
    try:
        if urlsplit(uri).scheme != "file":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.uri")
        if not context.trusted_artifact_roots:
            raise FrameworkError("POLICY_DENIED", path="trusted_artifact_roots")
        if os.name != "posix" or not all(
            hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")
        ):
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.local_read")
        source = local_path(uri, "model").resolve(strict=True)
        roots = []
        for uri in context.trusted_artifact_roots:
            if urlsplit(uri).scheme != "file":
                continue
            try:
                root = local_path(uri, "trusted_artifact_roots").resolve()
            except (OSError, RuntimeError):
                continue
            if source != root and source.is_relative_to(root):
                roots.append(root)
        if not roots:
            raise FrameworkError("POLICY_DENIED", path="model.uri")
        root = max(roots, key=lambda value: len(value.parts))
        return _read_beneath(root, source.relative_to(root))
    except FrameworkError:
        raise
    except NotImplementedError as cause:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.local_read") from cause
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except OSError as cause:
        if isinstance(cause, PermissionError) or cause.errno in {errno.ELOOP, errno.ENOTDIR}:
            code = "POLICY_DENIED"
        elif cause.errno in {errno.ENOMEM, errno.EMFILE, errno.ENFILE}:
            code = "RESOURCE_LIMIT"
        else:
            code = "DATA_INVALID"
        raise FrameworkError(code, path="model.uri") from cause
    except (ValidationError, ValueError, RuntimeError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.uri") from cause


def _read_beneath(root: Path, relative: Path) -> bytes:
    directories = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(root.anchor, directories)
    try:
        for part in root.parts[1:] + relative.parts[:-1]:
            child = os.open(part, directories, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        leaf = os.open(
            relative.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor
        )
        try:
            info = os.fstat(leaf)
            if not stat.S_ISREG(info.st_mode):
                raise FrameworkError("DATA_INVALID", path="model.uri")
            if info.st_size > MAX_ARTIFACT_BYTES:
                raise FrameworkError("RESOURCE_LIMIT", path="model.bundle")
            with os.fdopen(leaf, "rb", closefd=False) as stream:
                content = stream.read(MAX_ARTIFACT_BYTES + 1)
            if len(content) > MAX_ARTIFACT_BYTES:
                raise FrameworkError("RESOURCE_LIMIT", path="model.bundle")
            return content
        finally:
            os.close(leaf)
    finally:
        os.close(descriptor)
