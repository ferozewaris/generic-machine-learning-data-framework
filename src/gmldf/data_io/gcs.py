"""Generation-pinned Google Cloud Storage objects; no resumable publication."""

import io
import os
import re
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import SafeURI
from gmldf.data_io.object_store import ObjectBody, ObjectInfo, ObjectSemantics, ObjectStoreError

GCS_SEMANTICS = ObjectSemantics(
    connector="gcs", version_reads=True, create_if_absent=True, overwrite_condition="version"
)
MAX_SINGLE_PUT = 8 * 1024**2


def parse_gcs_uri(uri):
    try:
        parsed = urlsplit(TypeAdapter(SafeURI).validate_python(uri, strict=True))
        key = unquote(parsed.path[1:], encoding="utf-8", errors="strict")
        if (
            parsed.scheme != "gs"
            or re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]", parsed.netloc) is None
            or not 0 < len(key.encode("utf-8")) <= 1024
        ):
            raise ValueError("explicit_gcs_object_required")
        return parsed.netloc, key
    except (TypeError, ValueError) as cause:
        raise ConfigError("gcs.location", "credential_free_gcs_object_required") from cause


def _generation(value):
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[1-9][0-9]{0,19}", value) is None
        or int(value) >= 2**64
    ):
        raise ConfigError("gcs.version", "positive_canonical_generation_required")
    return int(value)


def _failure(cause):
    from google.api_core.exceptions import Forbidden, NotFound, PreconditionFailed, Unauthorized
    from google.auth.exceptions import GoogleAuthError

    if isinstance(cause, (Forbidden, Unauthorized, GoogleAuthError)):
        return "AUTH_FAILED", "not_committed"
    if isinstance(cause, (NotFound, PreconditionFailed)):
        return "DATA_INVALID", "not_committed"
    return "EXECUTION_FAILED", "unknown"


def _metadata(uri, blob):
    try:
        version = str(blob.generation)
        _generation(version)
        return ObjectInfo(uri=uri, size=blob.size, version=version, etag=blob.etag)
    except (TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="object.metadata") from cause


def require_runtime():
    if os.environ.get("DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA", "").lower() != "true":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="gcs.background_metadata")


class GCSStore:
    semantics = GCS_SEMANTICS

    def __init__(self, client, *, timeout_seconds):
        require_runtime()
        self._client, self._timeout = client, timeout_seconds

    def close(self):
        self._client.close()

    def _blob(self, uri, version=None):
        bucket, key = parse_gcs_uri(uri)
        generation = _generation(version) if version is not None else None
        return self._client.bucket(bucket).blob(key, generation=generation)

    def stat(self, uri, *, version=None):
        blob = self._blob(uri, version)
        try:
            blob.reload(timeout=self._timeout, retry=None)
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        return _metadata(uri, blob)

    def put(self, uri, stream, *, size, if_absent, expected_version, expected_etag):
        if size > MAX_SINGLE_PUT or expected_etag is not None:
            raise ObjectStoreError("CAPABILITY_UNSUPPORTED", commit_status="not_committed")
        if if_absent and expected_version is not None or not if_absent and expected_version is None:
            raise ConfigError("object.conditions", "absence_or_explicit_generation_required")
        condition = 0 if if_absent else _generation(expected_version)
        blob = self._blob(uri)
        try:
            blob.upload_from_file(
                stream,
                size=size,
                rewind=False,
                if_generation_match=condition,
                timeout=self._timeout,
                retry=None,
                checksum="crc32c",
            )
        except Exception as cause:
            code, status = _failure(cause)
            raise ObjectStoreError(code, commit_status=status) from cause
        return _metadata(uri, blob)

    def open(self, info, *, consistency):
        if consistency != "version" or info.version is None:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.snapshot")
        return ObjectBody(info, _RangeBody(self._blob(info.uri, info.version), info, self._timeout))


class _RangeBody(io.RawIOBase):
    def __init__(self, blob, info, timeout):
        self._blob, self._info, self._timeout = blob, info, timeout
        self._offset = 0

    def read(self, size=-1):
        if self.closed:
            raise ValueError("closed_body")
        if size == 0 or self._offset == self._info.size:
            return b""
        count = min(65536, self._info.size - self._offset, size if size > 0 else 65536)
        try:
            data = self._blob.download_as_bytes(
                start=self._offset,
                end=self._offset + count - 1,
                raw_download=True,
                if_generation_match=_generation(self._info.version),
                timeout=self._timeout,
                retry=None,
            )
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        if not isinstance(data, bytes) or len(data) != count:
            raise FrameworkError("DATA_INVALID", path="object.size")
        self._offset += len(data)
        return data


class GCSConnectionOptions(Spec):
    project: str


def validate_connection(connection):
    try:
        options = GCSConnectionOptions.model_validate(connection.options)
        if (
            re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", options.project) is None
            or connection.credential_refs
        ):
            raise ValueError("project_and_workload_identity_required")
    except (TypeError, ValueError) as cause:
        raise ConfigError(
            "connections.gcs", "native_project_and_workload_identity_required"
        ) from cause


def make_store(options, secrets, *, timeout_seconds):
    from google.cloud.storage import Client

    from gmldf.core.config import ConnectionSpec

    require_runtime()
    if os.environ.get("STORAGE_EMULATOR_HOST"):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="gcs.emulator")
    validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )
    client = Client(
        project=options["project"],
        client_options={
            "api_endpoint": "https://storage.googleapis.com",
            "universe_domain": "googleapis.com",
        },
    )
    return GCSStore(client, timeout_seconds=timeout_seconds)


SDK_DEPENDENCIES = {
    "google-cloud-storage": "3.17.2",
    "google-cloud-core": "2.8.0",
    "google-api-core": "2.44.0",
    "google-auth": "2.63.1",
    "google-crc32c": "1.9.0",
    "google-resumable-media": "2.11.0",
    "googleapis-common-protos": "1.76.0",
    "opentelemetry-api": "1.45.2",
    "proto-plus": "1.29.0",
    "protobuf": "7.36.2",
    "pyasn1": "0.6.5",
    "pyasn1-modules": "0.4.2",
    "requests": "2.34.2",
    "certifi": "2026.11.20",
    "charset-normalizer": "3.5.3",
    "idna": "3.20",
    "urllib3": "2.8.0",
    "cryptography": "50.0.2",
    "cffi": "2.1.1",
    "pycparser": "3.12",
    "typing-extensions": "4.16.0",
}


class GCSReader:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(GCS_SEMANTICS, "read", SDK_DEPENDENCIES, install_extra="gcs")

    def __init__(self, connections):
        self._connections = connections

    def validate(self, source, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
        from gmldf.data_io.object_formats import validate_read_format

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="pandas",
                profile="local",
                connector=source.connector,
                format=source.format,
            ),
            allowed=context.allowed_capabilities,
            path=f"sources.{source.id}.connector",
        )
        require_runtime()
        parse_gcs_uri(source.location)
        validate_connection(self._connections[source.connection])
        validate_read_format(source, context, GCS_SEMANTICS)

    def read(self, source, context):
        from gmldf.data_io.object_formats import read_object_frame

        self.validate(source, context)
        return read_object_frame(
            make_store, self._connections[source.connection], source, context, GCS_SEMANTICS
        )


class GCSWriter:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(
        GCS_SEMANTICS, "write", SDK_DEPENDENCIES, install_extra="gcs"
    )

    def __init__(self, connections):
        self._connections = connections

    def validate(self, sink, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
        from gmldf.data_io.object_formats import validate_write_format

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="pandas",
                profile="local",
                connector=sink.connector,
                format=sink.format,
                mode=sink.mode,
            ),
            allowed=context.allowed_capabilities,
            path=f"outputs.{sink.id}.connector",
        )
        require_runtime()
        parse_gcs_uri(sink.location)
        validate_connection(self._connections[sink.connection])
        validate_write_format(sink, context, GCS_SEMANTICS)

    def write(self, dataset, sink, context):
        from gmldf.data_io.object_formats import write_object_frame

        self.validate(sink, context)
        return write_object_frame(
            make_store, self._connections[sink.connection], dataset, sink, context, GCS_SEMANTICS
        )
