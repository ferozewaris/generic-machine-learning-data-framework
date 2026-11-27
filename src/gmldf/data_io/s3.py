"""Explicit general-purpose S3 objects; no bucket provisioning or multipart fallback."""

import re
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter, ValidationError

from gmldf.core.config import ConfigError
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
