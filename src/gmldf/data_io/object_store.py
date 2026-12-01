"""Storage-only batch transfers; format parsing remains in the selected codec."""

import hashlib
import math
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, BinaryIO, Literal, Protocol

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from gmldf.core.config import ConfigError, ConnectionSpec, OutputSpec, SourceSpec, Spec, Text
from gmldf.core.errors import ErrorInfo, FrameworkError
from gmldf.core.secrets import Credentials, public_error
from gmldf.core.types import Checksum, Manifest, RunContext, SafeURI, WriteReceipt
from gmldf.data_io.base import WriteFailure


@dataclass(frozen=True)
class ObjectSemantics:
    connector: Literal["s3", "adls", "gcs"]
    version_reads: bool = False
    conditional_reads: bool = False
    create_if_absent: bool = False
    overwrite_condition: Literal["etag", "version"] | None = None


class ObjectInfo(Manifest):
    uri: SafeURI
    size: Annotated[int, Field(ge=0)]
    version: Text | None = None
    etag: Text | None = None


class ObjectSnapshot(ObjectInfo):
    format: Literal["csv", "parquet"]
    consistency: Literal["version", "etag", "unversioned"]
    content_sha256: Checksum

    @property
    def source_version(self):
        return self.model_dump_json()


@dataclass(frozen=True)
class ObjectBody:
    info: ObjectInfo
    body: BinaryIO = field(repr=False)


class ObjectStore(Protocol):
    semantics: ObjectSemantics

    def stat(self, uri: str, *, version: str | None = None) -> ObjectInfo: ...
    def open(self, info: ObjectInfo, *, consistency: str) -> ObjectBody: ...
    def put(
        self,
        uri: str,
        stream: BinaryIO,
        *,
        size: int,
        if_absent: bool,
        expected_version: str | None,
        expected_etag: str | None,
    ) -> ObjectInfo: ...


class ObjectReadOptions(Spec):
    max_bytes: Annotated[int, Field(ge=1)]
    max_rows: Annotated[int, Field(ge=1)]
    expected_version: Text | None = None
    expected_etag: Text | None = None
    expected_sha256: Checksum | None = None
    allow_unversioned: bool = False
    timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    format_options: dict[str, JsonValue] = Field(default_factory=dict)


class ObjectWriteOptions(Spec):
    max_bytes: Annotated[int, Field(ge=1)]
    max_rows: Annotated[int, Field(ge=1)]
    expected_version: Text | None = None
    expected_etag: Text | None = None
    timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    format_options: dict[str, JsonValue] = Field(default_factory=dict)


class ObjectCancelled(FrameworkError):
    """Raised only after the transfer's owned stream/staging cleanup has finished."""

    def __init__(self):
        super().__init__("RESOURCE_LIMIT", path="object.cancellation")


class ObjectStoreError(FrameworkError):
    def __init__(
        self,
        code,
        *,
        commit_status: Literal["not_committed", "unknown", "committed"],
        info: ObjectInfo | None = None,
    ):
        self.commit_status = commit_status
        self.info = info
        super().__init__(code, path="object.publish")


class ObjectPublishFailure(WriteFailure):
    def __init__(self, receipt: WriteReceipt, error: ErrorInfo):
        self.receipt = WriteReceipt.model_validate_json(receipt.model_dump_json())
        FrameworkError.__init__(
            self,
            error.code,
            path=f"outputs.{receipt.output_id}.object",
            retry_safety=receipt.retry_safety,
        )


def check_context(context):
    if context.cancelled is not None:
        try:
            cancelled = context.cancelled()
            if type(cancelled) is not bool:
                raise TypeError("boolean_cancellation_required")
        except Exception as cause:
            raise FrameworkError("EXECUTION_FAILED", path="context.cancelled") from cause
        if cancelled:
            raise ObjectCancelled()
    if context.deadline is not None and datetime.now(timezone.utc) >= context.deadline:
        raise FrameworkError("RESOURCE_LIMIT", path="context.deadline")


def connect_store(factory, connection: ConnectionSpec, context: RunContext, *, timeout_seconds):
    check_context(context)
    try:
        if type(timeout_seconds) not in {float, int}:
            raise ValueError("numeric_timeout_required")
        timeout_seconds = float(timeout_seconds)
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("positive_finite_timeout_required")
    except (ValueError, OverflowError) as cause:
        raise ConfigError("object.timeout_seconds", "positive_finite_timeout_required") from cause
    if context.deadline is not None:
        timeout_seconds = min(
            timeout_seconds, (context.deadline - datetime.now(timezone.utc)).total_seconds()
        )
        if timeout_seconds <= 0:
            raise FrameworkError("RESOURCE_LIMIT", path="context.deadline")
    credentials = Credentials(connection, context.credential_resolver).resolve()
    check_context(context)
    try:
        return factory(connection.options, credentials, timeout_seconds=timeout_seconds)
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("AUTH_FAILED", path="connections") from cause


def _options(spec, semantics):
    prefix = f"sources.{spec.id}" if isinstance(spec, SourceSpec) else f"outputs.{spec.id}"
    if spec.connector != semantics.connector:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"{prefix}.connector")
    if spec.format not in {"csv", "parquet"}:
        raise ConfigError(f"{prefix}.format", "explicit_object_format_required")
    try:
        uri = TypeAdapter(SafeURI).validate_python(spec.location, strict=True)
        options = (
            ObjectReadOptions if isinstance(spec, SourceSpec) else ObjectWriteOptions
        ).model_validate(spec.options)
    except (ValidationError, TypeError) as cause:
        raise ConfigError(
            f"{prefix}.options", "explicit_bounded_object_options_required"
        ) from cause
    return uri, options


def _info(value):
    try:
        return ObjectInfo.model_validate_json(value.model_dump_json())
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="object.metadata") from cause


def read_options(source: SourceSpec, semantics: ObjectSemantics):
    uri, options = _options(source, semantics)
    if options.expected_version is not None and not semantics.version_reads:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.expected_version")
    if options.expected_etag is not None and not semantics.conditional_reads:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.expected_etag")
    if not options.allow_unversioned and not (
        semantics.version_reads or semantics.conditional_reads
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.snapshot")
    return uri, options


def _pin(info, options, semantics):
    if (
        options.expected_version is not None
        and options.expected_version != info.version
        or options.expected_etag is not None
        and options.expected_etag != info.etag
    ):
        raise FrameworkError("DATA_INVALID", path="object.version")
    if semantics.version_reads and info.version is not None:
        return "version"
    if semantics.conditional_reads and info.etag is not None:
        return "etag"
    if options.allow_unversioned:
        return "unversioned"
    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.snapshot")


def download_object(store: ObjectStore, source: SourceSpec, destination: Path, context: RunContext):
    uri, options = read_options(source, store.semantics)
    check_context(context)
    info = _info(store.stat(uri, version=options.expected_version))
    if info.uri != uri:
        raise FrameworkError("DATA_INVALID", path="object.location")
    consistency = _pin(info, options, store.semantics)
    if info.size > options.max_bytes:
        raise FrameworkError("RESOURCE_LIMIT", path="object.max_bytes")
    destination = Path(destination)
    created, succeeded = False, False
    try:
        with destination.open("xb") as target:
            created = True
            os.chmod(destination, 0o600)
            check_context(context)
            opened = store.open(info, consistency=consistency)
            try:
                if _info(opened.info) != info:
                    raise FrameworkError("DATA_INVALID", path="object.version")
                digest, total = hashlib.sha256(), 0
                while True:
                    check_context(context)
                    chunk = opened.body.read(min(65536, options.max_bytes - total + 1))
                    if type(chunk) is not bytes:
                        raise FrameworkError("DATA_INVALID", path="object.body")
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > options.max_bytes:
                        raise FrameworkError("RESOURCE_LIMIT", path="object.max_bytes")
                    if total > info.size:
                        raise FrameworkError("DATA_INVALID", path="object.size")
                    target.write(chunk)
                    digest.update(chunk)
                actual = "sha256:" + digest.hexdigest()
                if (
                    total != info.size
                    or options.expected_sha256 is not None
                    and actual != options.expected_sha256
                ):
                    raise FrameworkError("DATA_INVALID", path="object.checksum")
            finally:
                opened.body.close()
        succeeded = True
        return ObjectSnapshot(
            **info.model_dump(),
            format=source.format,
            consistency=consistency,
            content_sha256=actual,
        )
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="object.read") from cause
    finally:
        if created and not succeeded:
            destination.unlink(missing_ok=True)


def write_options(sink: OutputSpec, semantics: ObjectSemantics):
    uri, options = _options(sink, semantics)
    if sink.mode not in {"error_if_exists", "overwrite"}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path=f"outputs.{sink.id}.mode")
    if sink.mode == "error_if_exists":
        if not semantics.create_if_absent:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.atomic_create")
        if options.expected_version is not None or options.expected_etag is not None:
            raise ConfigError("object.conditions", "create_requires_absence_only")
    else:
        condition = semantics.overwrite_condition
        if condition is None:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.conditional_overwrite")
        selected = options.expected_etag if condition == "etag" else options.expected_version
        other = options.expected_version if condition == "etag" else options.expected_etag
        if selected is None or other is not None:
            raise ConfigError(
                "object.conditions", "explicit_supported_overwrite_condition_required"
            )
    return uri, options


def publish_object(
    store: ObjectStore,
    payload: Path,
    sink: OutputSpec,
    context: RunContext,
    *,
    row_count: int | None,
    source_version: str | None = None,
):
    uri, options = write_options(sink, store.semantics)
    if row_count is not None and (
        type(row_count) is not int or not 0 <= row_count <= options.max_rows
    ):
        raise FrameworkError("RESOURCE_LIMIT", path="object.max_rows")
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=uri,
        mode=sink.mode,
        commit_status="not_committed",
        retry_safety="never",
        source_version=source_version,
    )
    attempted, confirmed, payload_size = False, None, None
    try:
        check_context(context)
        if not hasattr(os, "O_NOFOLLOW"):
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.staging")
        descriptor = os.open(payload, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise FrameworkError("DATA_INVALID", path="object.staging")
            if metadata.st_size > options.max_bytes:
                raise FrameworkError("RESOURCE_LIMIT", path="object.max_bytes")
            payload_size = metadata.st_size
            check_context(context)
            attempted = True
            confirmed = _info(
                store.put(
                    uri,
                    stream,
                    size=metadata.st_size,
                    if_absent=sink.mode == "error_if_exists",
                    expected_version=options.expected_version,
                    expected_etag=options.expected_etag,
                )
            )
            if confirmed.uri != uri or confirmed.size != metadata.st_size:
                confirmed = None
                raise FrameworkError("DATA_INVALID", path="object.commit")
        return receipt.model_copy(
            update={
                "commit_status": "committed",
                "row_count": row_count,
                "commit_id": confirmed.version or confirmed.etag,
            }
        )
    except ObjectCancelled:
        raise
    except Exception as cause:
        status = (
            "committed" if confirmed is not None else "unknown" if attempted else "not_committed"
        )
        if isinstance(cause, ObjectStoreError):
            status, confirmed = "unknown", None
            if cause.commit_status in {"not_committed", "unknown"}:
                status = cause.commit_status
            elif cause.commit_status == "committed":
                try:
                    candidate = _info(cause.info)
                except FrameworkError:
                    pass  # Malformed evidence leaves the attempted write uncertain.
                else:
                    if candidate.uri == uri and candidate.size == payload_size:
                        status, confirmed = "committed", candidate
        failed = receipt.model_copy(
            update={
                "commit_status": status,
                "retry_safety": "unknown" if status == "unknown" else "never",
                "row_count": row_count if status == "committed" else None,
                "commit_id": confirmed.version or confirmed.etag if confirmed is not None else None,
            }
        )
        raise ObjectPublishFailure(failed, public_error(cause)) from cause
