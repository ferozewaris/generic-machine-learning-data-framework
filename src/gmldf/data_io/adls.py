"""ADLS Gen2 files through Blob interoperability; explicit public Azure accounts."""

import io
import re
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import SafeURI
from gmldf.data_io.object_store import ObjectBody, ObjectInfo, ObjectSemantics, ObjectStoreError

ADLS_SEMANTICS = ObjectSemantics(
    connector="adls", conditional_reads=True, create_if_absent=True, overwrite_condition="etag"
)
MAX_SINGLE_PUT = 4 * 1024**2


def parse_adls_uri(uri):
    try:
        parsed = urlsplit(TypeAdapter(SafeURI).validate_python(uri, strict=True))
        match = re.fullmatch(r"([a-z0-9]{3,24})\.(?:dfs|blob)\.core\.windows\.net", parsed.netloc)
        container, separator, path = parsed.path[1:].partition("/")
        path = unquote(path, encoding="utf-8", errors="strict")
        if (
            parsed.scheme != "https"
            or not match
            or not separator
            or not path
            or len(path) > 1024
            or re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", container) is None
        ):
            raise ValueError("explicit_azure_file_required")
        return match[1], container, path
    except (TypeError, ValueError) as cause:
        raise ConfigError("adls.location", "credential_free_azure_https_file_required") from cause


def _failure(cause):
    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceExistsError,
        ResourceModifiedError,
        ResourceNotFoundError,
    )

    if isinstance(cause, ClientAuthenticationError) or getattr(cause, "status_code", None) in {
        401,
        403,
    }:
        return "AUTH_FAILED", "not_committed"
    if (
        isinstance(cause, (ResourceExistsError, ResourceNotFoundError, ResourceModifiedError))
        or isinstance(cause, HttpResponseError)
        and cause.status_code in {404, 409, 412}
    ):
        return "DATA_INVALID", "not_committed"
    return "EXECUTION_FAILED", "unknown"


class ADLSStore:
    semantics = ADLS_SEMANTICS

    def __init__(self, service, account, *, timeout_seconds, credential=None):
        self._service, self._account = service, account
        self._timeout, self._credential = timeout_seconds, credential

    def close(self):
        try:
            self._service.close()
        finally:
            if self._credential is not None:
                self._credential.close()

    def _blob(self, uri):
        account, container, path = parse_adls_uri(uri)
        if account != self._account:
            raise ConfigError("adls.location", "connection_account_mismatch")
        return self._service.get_blob_client(container, path)

    def put(self, uri, stream, *, size, if_absent, expected_version, expected_etag):
        from azure.core import MatchConditions
        from azure.storage.blob import BlobType

        if size > MAX_SINGLE_PUT or expected_version is not None:
            raise ObjectStoreError("CAPABILITY_UNSUPPORTED", commit_status="not_committed")
        if if_absent and expected_etag is not None or not if_absent and expected_etag is None:
            raise ConfigError("object.conditions", "absence_or_explicit_etag_required")
        conditions = (
            {}
            if if_absent
            else {"etag": expected_etag, "match_condition": MatchConditions.IfNotModified}
        )
        try:
            response = self._blob(uri).upload_blob(
                stream,
                length=size,
                blob_type=BlobType.BLOCKBLOB,
                overwrite=not if_absent,
                max_concurrency=1,
                retry_total=0,
                timeout=max(1, int(self._timeout)),
                **conditions,
            )
        except Exception as cause:
            code, status = _failure(cause)
            raise ObjectStoreError(code, commit_status=status) from cause
        return ObjectInfo(uri=uri, size=size, etag=response.get("etag"))

    def stat(self, uri, *, version=None):
        if version is not None:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.version")
        blob = self._blob(uri)
        try:
            properties = blob.get_blob_properties(retry_total=0, timeout=max(1, int(self._timeout)))
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        return ObjectInfo(uri=uri, size=properties.size, etag=properties.etag)

    def open(self, info, *, consistency):
        if consistency != "etag" or info.etag is None:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.snapshot")
        return ObjectBody(info, _RangeBody(self._blob(info.uri), info, self._timeout))


class _RangeBody(io.RawIOBase):
    def __init__(self, blob, info, timeout):
        self._blob, self._info, self._timeout = blob, info, timeout
        self._offset = 0

    def read(self, size=-1):
        from azure.core import MatchConditions

        if self.closed:
            raise ValueError("closed_body")
        if size == 0 or self._offset == self._info.size:
            return b""
        count = min(65536, self._info.size - self._offset, size if size > 0 else 65536)
        try:
            # Each finite range is fully consumed; no live response escapes this call.
            download = self._blob.download_blob(
                offset=self._offset,
                length=count,
                etag=self._info.etag,
                match_condition=MatchConditions.IfNotModified,
                max_concurrency=1,
                retry_total=0,
                timeout=max(1, int(self._timeout)),
            )
            data = download.readall()
        except Exception as cause:
            code, _ = _failure(cause)
            raise FrameworkError(code, path="object.location") from cause
        if not isinstance(data, bytes) or len(data) != count:
            raise FrameworkError("DATA_INVALID", path="object.size")
        self._offset += len(data)
        return data


class ADLSConnectionOptions(Spec):
    account_name: str


def validate_connection(connection):
    try:
        options = ADLSConnectionOptions.model_validate(connection.options)
        if re.fullmatch(r"[a-z0-9]{3,24}", options.account_name) is None or set(
            connection.credential_refs
        ) not in (set(), {"account_key"}):
            raise ValueError("account_and_identity_required")
    except (ValueError, TypeError) as cause:
        raise ConfigError(
            "connections.adls", "native_azure_account_and_identity_required"
        ) from cause


def connection_for(spec, connections):
    if spec.connection not in connections:
        raise ConfigError("connections.adls", "named_connection_required")
    connection = connections[spec.connection]
    validate_connection(connection)
    account, _, _ = parse_adls_uri(spec.location)
    if account != connection.options["account_name"]:
        raise ConfigError("adls.location", "connection_account_mismatch")
    return connection


def make_store(options, secrets, *, timeout_seconds):
    from azure.storage.blob import BlobServiceClient

    from gmldf.core.config import ConnectionSpec

    validate_connection(
        ConnectionSpec(options=options, credential_refs={name: "resolved" for name in secrets})
    )
    owned_credential = None
    if secrets:
        credential = secrets["account_key"].reveal()
    else:
        from azure.identity import DefaultAzureCredential

        owned_credential = DefaultAzureCredential(
            exclude_interactive_browser_credential=True,
            connection_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retry_total=0,
        )
        credential = owned_credential
    try:
        client = BlobServiceClient(
            f"https://{options['account_name']}.blob.core.windows.net",
            credential=credential,
            connection_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retry_total=0,
            max_single_put_size=MAX_SINGLE_PUT,
            max_block_size=MAX_SINGLE_PUT,
            max_single_get_size=65536,
            max_chunk_get_size=65536,
        )
    except Exception:
        if owned_credential is not None:
            owned_credential.close()
        raise
    return ADLSStore(
        client,
        options["account_name"],
        timeout_seconds=timeout_seconds,
        credential=owned_credential,
    )


SDK_DEPENDENCIES = {
    "azure-storage-blob": "12.31.1",
    "azure-core": "1.41.0",
    "azure-identity": "1.27.0",
    "certifi": "2026.11.20",
    "cffi": "2.1.1",
    "charset-normalizer": "3.5.3",
    "cryptography": "50.0.2",
    "idna": "3.20",
    "isodate": "0.7.2",
    "msal": "1.39.0",
    "msal-extensions": "1.3.1",
    "pycparser": "3.12",
    "PyJWT": "2.15.1",
    "requests": "2.34.2",
    "urllib3": "2.8.0",
    "typing-extensions": "4.16.0",
}


class ADLSReader:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(
        ADLS_SEMANTICS, "read", SDK_DEPENDENCIES, install_extra="adls"
    )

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
        connection_for(source, self._connections)
        validate_read_format(source, context, ADLS_SEMANTICS)

    def read(self, source, context):
        from gmldf.data_io.object_formats import read_object_frame

        self.validate(source, context)
        return read_object_frame(
            make_store, self._connections[source.connection], source, context, ADLS_SEMANTICS
        )


class ADLSWriter:
    from gmldf.data_io.object_formats import object_capabilities

    capabilities = object_capabilities(
        ADLS_SEMANTICS, "write", SDK_DEPENDENCIES, install_extra="adls"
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
        connection_for(sink, self._connections)
        validate_write_format(sink, context, ADLS_SEMANTICS)

    def write(self, dataset, sink, context):
        from gmldf.data_io.object_formats import write_object_frame

        self.validate(sink, context)
        return write_object_frame(
            make_store, self._connections[sink.connection], dataset, sink, context, ADLS_SEMANTICS
        )
