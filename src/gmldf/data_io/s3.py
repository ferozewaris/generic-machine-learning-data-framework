"""Explicit general-purpose S3 objects; no bucket provisioning or multipart fallback."""

import re
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter, ValidationError

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import SafeURI
from gmldf.data_io.object_store import ObjectBody, ObjectInfo, ObjectSemantics, ObjectStoreError

S3_SEMANTICS = ObjectSemantics(
    connector="s3",
    version_reads=True,
    conditional_reads=True,
    create_if_absent=True,
    overwrite_condition="etag",
)
SDK_DEPENDENCIES = {
    "boto3": "1.44.12",
    "botocore": "1.44.12",
    "s3transfer": "0.19.3",
    "jmespath": "1.1.0",
    "urllib3": "2.8.0",
}
MAX_SINGLE_PUT = 5 * 1024**3


def parse_s3_uri(uri):
    try:
        uri = TypeAdapter(SafeURI).validate_python(uri, strict=True)
        parsed = urlsplit(uri)
        bucket = parsed.netloc
        key = unquote(parsed.path[1:], encoding="utf-8", errors="strict")
        if (
            parsed.scheme != "s3"
            or re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket) is None
            or bucket.endswith("--x-s3")
            or not 0 < len(key.encode("utf-8")) <= 1024
        ):
            raise ValueError("explicit_general_purpose_bucket_and_key_required")
        return bucket, key
    except (TypeError, ValueError, ValidationError) as cause:
        raise ConfigError("s3.location", "credential_free_s3_object_required") from cause


def _params(uri):
    bucket, key = parse_s3_uri(uri)
    return {"Bucket": bucket, "Key": key}


def _metadata(uri, response, *, size=None):
    try:
        if response.get("DeleteMarker"):
            raise ValueError("live_object_required")
        version = response.get("VersionId")
        return ObjectInfo(
            uri=uri,
            size=response.get("ContentLength") if size is None else size,
            version=None if version == "null" else version,
            etag=response.get("ETag"),
        )
    except (AttributeError, TypeError, ValueError) as cause:
        raise FrameworkError("DATA_INVALID", path="object.metadata") from cause


def _failure(cause):
    from botocore.exceptions import ClientError, NoCredentialsError, PartialCredentialsError

    if isinstance(cause, (NoCredentialsError, PartialCredentialsError)):
        return "AUTH_FAILED", "not_committed"
    if isinstance(cause, ClientError):
        response = cause.response
        code = response.get("Error", {}).get("Code")
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {
            "AccessDenied",
            "InvalidAccessKeyId",
            "SignatureDoesNotMatch",
            "ExpiredToken",
            "TokenRefreshRequired",
        } or status in {401, 403}:
            return "AUTH_FAILED", "not_committed"
        if code in {
            "NoSuchKey",
            "NoSuchBucket",
            "NoSuchVersion",
            "PreconditionFailed",
        } or status in {404, 412}:
            return "DATA_INVALID", "not_committed"
    return "EXECUTION_FAILED", "unknown"


class S3Store:
    semantics = S3_SEMANTICS

    def __init__(self, client, *, owned=False):
        if client.meta.config.retries.get("total_max_attempts") != 1:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="connections.retries")
        self._client, self._owned = client, owned

    def close(self):
        if self._owned:
            self._client.close()

    def stat(self, uri, *, version=None):
        params = _params(uri)
        if version is not None:
            params["VersionId"] = version
        try:
            response = self._client.head_object(**params)
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        return _metadata(uri, response)

    def open(self, info, *, consistency):
        params = _params(info.uri)
        if consistency == "version":
            if info.version is None:
                raise FrameworkError("DATA_INVALID", path="object.version")
            params["VersionId"] = info.version
        elif consistency not in {"etag", "unversioned"}:
            raise ConfigError("object.consistency", "supported_pinning_required")
        if consistency in {"version", "etag"} and info.etag is not None:
            params["IfMatch"] = info.etag
        if consistency == "etag" and info.etag is None:
            raise FrameworkError("DATA_INVALID", path="object.etag")
        try:
            response = self._client.get_object(**params)
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        body = response.get("Body")
        try:
            metadata = _metadata(info.uri, response)
            if not callable(getattr(body, "read", None)) or not callable(
                getattr(body, "close", None)
            ):
                raise FrameworkError("DATA_INVALID", path="object.body")
            return ObjectBody(metadata, body)
        except Exception:
            if callable(getattr(body, "close", None)):
                body.close()
            raise

    def put(self, uri, stream, *, size, if_absent, expected_version, expected_etag):
        params = {**_params(uri), "Body": stream, "ContentLength": size}
        if size > MAX_SINGLE_PUT or expected_version is not None:
            raise ObjectStoreError("CAPABILITY_UNSUPPORTED", commit_status="not_committed")
        if if_absent:
            if expected_etag is not None:
                raise ConfigError("object.conditions", "absence_only_required")
            params["IfNoneMatch"] = "*"
        elif expected_etag is not None:
            params["IfMatch"] = expected_etag
        else:
            raise ConfigError("object.conditions", "explicit_etag_required")
        try:
            response = self._client.put_object(**params)
        except Exception as cause:
            code, status = _failure(cause)
            raise ObjectStoreError(code, commit_status=status) from cause
        return _metadata(uri, response, size=size)


class S3ConnectionOptions(Spec):
    region_name: str | None = None


def validate_connection(connection):
    try:
        options = S3ConnectionOptions.model_validate(connection.options)
        names = set(connection.credential_refs)
        if (
            options.region_name is not None
            and re.fullmatch(r"[a-z0-9-]+", options.region_name) is None
        ):
            raise ValueError("region_name_required")
        if names not in (
            set(),
            {"access_key_id", "secret_access_key"},
            {"access_key_id", "secret_access_key", "session_token"},
        ):
            raise ValueError("identity_or_complete_key_pair_required")
    except (TypeError, ValueError) as cause:
        raise ConfigError("connections.s3", "native_s3_identity_and_options_required") from cause


def make_store(options, secrets, *, timeout_seconds):
    import boto3
    from botocore.config import Config

    from gmldf.core.config import ConnectionSpec

    validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )
    client = boto3.session.Session().client(
        "s3",
        region_name=options.get("region_name"),
        config=Config(
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retries={"total_max_attempts": 1},
            signature_version="s3v4",
        ),
        **{f"aws_{name}": secret.reveal() for name, secret in secrets.items()},
    )
    return S3Store(client, owned=True)


class S3Reader:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(S3_SEMANTICS, "read", SDK_DEPENDENCIES, install_extra="s3")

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
        parse_s3_uri(source.location)
        validate_connection(self._connections[source.connection])
        validate_read_format(source, context, S3_SEMANTICS)

    def read(self, source, context):
        from gmldf.data_io.object_formats import read_object_frame

        self.validate(source, context)
        return read_object_frame(
            make_store, self._connections[source.connection], source, context, S3_SEMANTICS
        )


class S3Writer:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(S3_SEMANTICS, "write", SDK_DEPENDENCIES, install_extra="s3")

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
        parse_s3_uri(sink.location)
        validate_connection(self._connections[sink.connection])
        validate_write_format(sink, context, S3_SEMANTICS)

    def write(self, dataset, sink, context):
        from gmldf.data_io.object_formats import write_object_frame

        self.validate(sink, context)
        return write_object_frame(
            make_store, self._connections[sink.connection], dataset, sink, context, S3_SEMANTICS
        )
