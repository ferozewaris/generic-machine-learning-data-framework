"""Actual Azure SDK HTTP contracts; an in-memory transport is not live ADLS."""

import io

import pytest
from azure.core.pipeline.transport import HttpResponse, HttpTransport
from azure.storage.blob import BlobServiceClient

from gmldf.core.config import ConfigError
from gmldf.data_io.adls import ADLSStore, parse_adls_uri
from gmldf.data_io.object_store import ObjectStoreError

URI = "https://testaccount.dfs.core.windows.net/files/folder/data.csv"


class Response(HttpResponse):
    def __init__(self, request, status, headers, body=b""):
        super().__init__(request, None)
        self.status_code, self.headers, self.payload = status, headers, body
        self.content_type = headers.get("Content-Type")

    def body(self):
        return self.payload

    def text(self, encoding=None):
        return self.payload.decode(encoding or "utf-8")

    def stream_download(self, pipeline, **kwargs):
        class Stream:
            def __init__(self, response):
                self.response = response
                payload = response.payload
                self._chunks = iter([payload])
                self.content_length = len(payload)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._chunks)

        return Stream(self)


class Transport(HttpTransport):
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def open(self):
        pass

    def close(self):
        pass

    def __exit__(self, *args):
        self.close()

    def send(self, request, **kwargs):
        self.requests.append(request)
        assert self.responses, "unexpected extra SDK request/retry"
        status, headers, body = self.responses.pop(0)
        return Response(request, status, headers, body)


def store(responses):
    transport = Transport(responses)
    client = BlobServiceClient(
        "https://testaccount.blob.core.windows.net",
        credential="dGVzdA==",
        retry_total=0,
        transport=transport,
        max_single_put_size=4 * 1024**2,
        max_single_get_size=65536,
        max_chunk_get_size=65536,
    )
    return ADLSStore(client, "testaccount", timeout_seconds=2), transport


@pytest.mark.parametrize(
    "uri", [URI, "https://testaccount.blob.core.windows.net/files/folder/data.csv"]
)
def test_adls_explicit_https_file_address(uri):
    assert parse_adls_uri(uri) == ("testaccount", "files", "folder/data.csv")


@pytest.mark.parametrize(
    "uri",
    [
        "http://testaccount.dfs.core.windows.net/files/data",
        "https://user:secret@testaccount.dfs.core.windows.net/files/data",
        "https://testaccount.dfs.core.windows.net/files/data?sig=secret",
        "https://untrusted.example/files/data",
        "https://testaccount.dfs.core.windows.net/files",
    ],
)
def test_adls_rejects_unsafe_or_incomplete_locations(uri):
    with pytest.raises(ConfigError):
        parse_adls_uri(uri)


def test_native_sdk_create_is_conditional_block_blob():
    sdk, transport = store([(201, {"ETag": '"e1"'}, b"")])
    info = sdk.put(
        URI, io.BytesIO(b"data"), size=4, if_absent=True, expected_version=None, expected_etag=None
    )
    request = transport.requests[0]
    assert request.method == "PUT"
    assert request.headers["If-None-Match"] == "*"
    assert request.headers["x-ms-blob-type"] == "BlockBlob"
    assert info.size == 4 and info.etag == '"e1"'
    assert not transport.responses
    sdk.close()


def test_native_sdk_overwrite_requires_matching_etag():
    sdk, transport = store([(201, {"ETag": '"e2"'}, b"")])
    sdk.put(
        URI,
        io.BytesIO(b"data"),
        size=4,
        if_absent=False,
        expected_version=None,
        expected_etag='"e1"',
    )
    assert transport.requests[0].headers["If-Match"] == '"e1"'
    sdk.close()


@pytest.mark.parametrize(
    "status,code,commit",
    [
        (403, "AUTH_FAILED", "not_committed"),
        (412, "DATA_INVALID", "not_committed"),
        (500, "EXECUTION_FAILED", "unknown"),
    ],
)
def test_native_errors_are_safe_and_not_retried(status, code, commit):
    sdk, transport = store([(status, {"x-ms-error-code": "Failure"}, b"")])
    with pytest.raises(ObjectStoreError) as failure:
        sdk.put(
            URI,
            io.BytesIO(b"data"),
            size=4,
            if_absent=True,
            expected_version=None,
            expected_etag=None,
        )
    assert failure.value.error.code == code and failure.value.commit_status == commit
    assert len(transport.requests) == 1
    sdk.close()


def test_native_head_and_bounded_get_preserve_etag():
    sdk, transport = store(
        [
            (200, {"Content-Length": "4", "ETag": '"e1"', "x-ms-blob-type": "BlockBlob"}, b""),
            (
                206,
                {
                    "Content-Length": "4",
                    "Content-Range": "bytes 0-3/4",
                    "ETag": '"e1"',
                    "x-ms-blob-type": "BlockBlob",
                },
                b"data",
            ),
        ]
    )
    info = sdk.stat(URI)
    opened = sdk.open(info, consistency="etag")
    assert opened.info == info
    assert opened.body.read(65536) == b"data"
    assert opened.body.read(65536) == b""
    assert transport.requests[-1].headers["If-Match"] == '"e1"'
    assert transport.requests[-1].headers["x-ms-range"] == "bytes=0-3"
    opened.body.close()
    with pytest.raises(ValueError):
        opened.body.read(1)
    sdk.close()


def test_read_rejects_other_account_or_unpinned_body_without_http():
    sdk, transport = store([])
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.object_store import ObjectInfo

    with pytest.raises(ConfigError):
        sdk.stat(URI.replace("testaccount", "otheraccount"))
    with pytest.raises(FrameworkError):
        sdk.open(ObjectInfo(uri=URI, size=4), consistency="etag")
    assert not transport.requests
    sdk.close()


@pytest.mark.parametrize(
    "connection",
    [
        {"options": {}},
        {"options": {"account_name": "INVALID"}},
        {"options": {"account_name": "testaccount", "endpoint_url": "https://unsafe"}},
        {"options": {"account_name": "testaccount"}, "credential_refs": {"sas_token": "secret"}},
    ],
)
def test_connection_rejects_unknown_endpoints_and_inline_or_unsupported_identity(connection):
    from gmldf.core.config import ConnectionSpec
    from gmldf.data_io.adls import validate_connection

    with pytest.raises(ConfigError):
        validate_connection(ConnectionSpec.model_validate(connection))


def test_factory_configures_owned_finite_transport_without_accessing_account(monkeypatch):
    from gmldf.core.secrets import Secret
    from gmldf.data_io.adls import make_store

    captured = {}

    class Service:
        closed = False

        def __init__(self, account_url, **kwargs):
            captured.update(account_url=account_url, **kwargs)

        def close(self):
            self.closed = True

    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", Service)
    sdk = make_store(
        {"account_name": "testaccount"}, {"account_key": Secret("test-key")}, timeout_seconds=2
    )
    assert captured["account_url"] == "https://testaccount.blob.core.windows.net"
    assert captured["credential"] == "test-key"
    assert captured["connection_timeout"] == captured["read_timeout"] == 2
    assert captured["retry_total"] == 0
    service = sdk._service
    sdk.close()
    assert service.closed


def test_execution_selects_planned_adls_provider_without_identity_access(monkeypatch, tmp_path):
    from test_object_formats import options
    from test_object_store import context

    from gmldf.core.config import validate_config
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.adls import ADLSReader, ADLSWriter
    from gmldf.execution.local import _providers

    def forbidden(*args, **kwargs):
        pytest.fail("unverified provider accessed Azure")

    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", forbidden)
    config = validate_config(
        {
            "schema_version": 1,
            "name": "adls",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {"azure": {"options": {"account_name": "testaccount"}}},
            "sources": [
                {
                    "id": "raw",
                    "connector": "adls",
                    "connection": "azure",
                    "format": "csv",
                    "location": URI,
                    "columns": {"value": "int64"},
                    "options": options("csv"),
                }
            ],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "raw",
                    "connector": "adls",
                    "connection": "azure",
                    "format": "parquet",
                    "location": URI + ".parquet",
                    "options": options("parquet", write=True),
                }
            ],
        }
    )
    providers = _providers(config)
    reader, writer = providers.readers["adls"], providers.writers["adls"]
    assert isinstance(reader, ADLSReader) and isinstance(writer, ADLSWriter)
    assert all(cap.status == "planned" for cap in (*reader.capabilities, *writer.capabilities))
    with pytest.raises(FrameworkError) as failure:
        reader.read(config.sources[0], context(tmp_path, credential_resolver=forbidden))
    assert failure.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_pinned_download_uses_multiple_finite_sdk_ranges():
    from gmldf.data_io.object_store import ObjectInfo

    payload = b"a" * 65536 + b"tail"
    sdk, transport = store(
        [
            (
                206,
                {
                    "Content-Length": "65536",
                    "Content-Range": "bytes 0-65535/65540",
                    "ETag": '"e1"',
                    "x-ms-blob-type": "BlockBlob",
                },
                payload[:65536],
            ),
            (
                206,
                {
                    "Content-Length": "4",
                    "Content-Range": "bytes 65536-65539/65540",
                    "ETag": '"e1"',
                    "x-ms-blob-type": "BlockBlob",
                },
                payload[65536:],
            ),
        ]
    )
    opened = sdk.open(ObjectInfo(uri=URI, size=len(payload), etag='"e1"'), consistency="etag")
    try:
        assert opened.body.read(999999) == payload[:65536]
        assert opened.body.read(999999) == payload[65536:]
        assert opened.body.read(999999) == b""
        assert all(request.headers["If-Match"] == '"e1"' for request in transport.requests)
        assert transport.requests[1].headers["x-ms-range"] == "bytes=65536-65539"
    finally:
        opened.body.close()
        sdk.close()


def test_oversized_single_put_is_rejected_before_http():
    sdk, transport = store([])
    with pytest.raises(ObjectStoreError) as error:
        sdk.put(
            URI,
            io.BytesIO(),
            size=4 * 1024**2 + 1,
            if_absent=True,
            expected_version=None,
            expected_etag=None,
        )
    assert error.value.commit_status == "not_committed" and not transport.requests
    sdk.close()


def test_offline_connection_binding_rejects_other_account_and_missing_reference():
    from gmldf.core.config import ConnectionSpec, SourceSpec
    from gmldf.data_io.adls import connection_for

    source = SourceSpec(id="raw", connector="adls", location=URI, connection="azure", format="csv")
    for connections in [{}, {"azure": ConnectionSpec(options={"account_name": "otheraccount"})}]:
        with pytest.raises(ConfigError):
            connection_for(source, connections)
    connection = ConnectionSpec(options={"account_name": "testaccount"})
    assert connection_for(source, {"azure": connection}) == connection
