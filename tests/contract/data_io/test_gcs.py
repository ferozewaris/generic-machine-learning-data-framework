"""Native Google SDK requests with a local HTTP fake; no cloud certification."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from google.auth.credentials import AnonymousCredentials
from google.auth.transport.requests import AuthorizedSession
from google.cloud.storage import Client

from gmldf.core.config import ConfigError
from gmldf.data_io.gcs import GCSStore, parse_gcs_uri
from gmldf.data_io.object_store import ObjectStoreError

URI = "gs://isolated-bucket/folder/data.csv"
METADATA = {
    "bucket": "isolated-bucket",
    "name": "folder/data.csv",
    "size": "4",
    "generation": "11",
    "etag": "E1",
}


@pytest.fixture(autouse=True)
def explicit_sdk_runtime(monkeypatch):
    monkeypatch.setenv("DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA", "true")


class HTTP(AuthorizedSession):
    def __init__(self, responses):
        super().__init__(AnonymousCredentials())
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        assert self.responses, "unexpected SDK request/retry"
        status, body, headers = self.responses.pop(0)
        response = requests.Response()
        response.status_code, response.url = status, url
        response._content, response._content_consumed = body, True
        from urllib3.response import HTTPResponse

        response.raw = HTTPResponse(body=io.BytesIO(body), preload_content=False)
        response.headers.update(headers)
        response.request = requests.Request(method, url).prepare()
        return response


def store(responses):
    http = HTTP(responses)
    client = Client(project="test-project", credentials=AnonymousCredentials(), _http=http)
    return GCSStore(client, timeout_seconds=2), http


def test_uri_preserves_opaque_key_and_rejects_credentials():
    assert parse_gcs_uri(URI) == ("isolated-bucket", "folder/data.csv")
    assert parse_gcs_uri("gs://isolated-bucket//%E6%95%B0%E6%8D%AE") == ("isolated-bucket", "/数据")
    for uri in [
        "gs://isolated-bucket",
        "http://isolated-bucket/key",
        "gs://user:secret@isolated-bucket/key",
        URI + "?token=secret",
        "gs://isolated-bucket/%FF",
    ]:
        with pytest.raises(ConfigError):
            parse_gcs_uri(uri)


@pytest.mark.parametrize("absent,version,condition", [(True, None, "0"), (False, "10", "10")])
def test_native_upload_uses_generation_condition(absent, version, condition):
    sdk, http = store([(200, json.dumps(METADATA).encode(), {"Content-Type": "application/json"})])
    info = sdk.put(
        URI,
        io.BytesIO(b"data"),
        size=4,
        if_absent=absent,
        expected_version=version,
        expected_etag=None,
    )
    method, url, kwargs = http.calls[0]
    assert method == "POST" and parse_qs(urlsplit(url).query)["ifGenerationMatch"] == [condition]
    assert kwargs["timeout"] == 2
    assert b"crc32c" in kwargs["data"]
    assert info.version == "11" and info.size == 4 and info.etag == "E1"
    assert len(http.calls) == 1
    sdk.close()


def test_head_and_range_download_pin_generation():
    sdk, http = store(
        [
            (200, json.dumps(METADATA).encode(), {"Content-Type": "application/json"}),
            (206, b"data", {"Content-Length": "4", "Content-Range": "bytes 0-3/4"}),
        ]
    )
    info = sdk.stat(URI, version="11")
    opened = sdk.open(info, consistency="version")
    try:
        assert opened.body.read(65536) == b"data"
        assert opened.body.read(65536) == b""
        method, url, kwargs = http.calls[-1]
        assert method == "GET" and kwargs["headers"]["range"] == "bytes=0-3"
        params = parse_qs(urlsplit(url).query)
        assert params["generation"] == params["ifGenerationMatch"] == ["11"]
        assert opened.info == info
    finally:
        opened.body.close()
        sdk.close()


@pytest.mark.parametrize(
    "status,code,commit",
    [
        (403, "AUTH_FAILED", "not_committed"),
        (412, "DATA_INVALID", "not_committed"),
        (500, "EXECUTION_FAILED", "unknown"),
    ],
)
def test_native_error_receipt_is_safe_and_not_retried(status, code, commit):
    sdk, http = store(
        [(status, b'{"error":{"message":"secret"}}', {"Content-Type": "application/json"})]
    )
    with pytest.raises(ObjectStoreError) as error:
        sdk.put(
            URI,
            io.BytesIO(b"data"),
            size=4,
            if_absent=True,
            expected_version=None,
            expected_etag=None,
        )
    assert error.value.error.code == code and error.value.commit_status == commit
    assert "secret" not in str(error.value) and len(http.calls) == 1
    sdk.close()


def test_sdk_background_metadata_is_rejected_without_operator_opt_out(monkeypatch):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.gcs import require_runtime

    monkeypatch.delenv("DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA")
    with pytest.raises(FrameworkError) as error:
        require_runtime()
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_factory_uses_native_endpoint_and_workload_identity_without_network(monkeypatch):
    from gmldf.data_io.gcs import make_store

    captured = {}

    class LocalClient:
        closed = False

        def __init__(self, **kwargs):
            captured.update(kwargs)

        def close(self):
            self.closed = True

    monkeypatch.setattr("google.cloud.storage.Client", LocalClient)
    sdk = make_store({"project": "test-project"}, {}, timeout_seconds=2)
    assert captured["project"] == "test-project"
    assert captured["client_options"]["api_endpoint"] == "https://storage.googleapis.com"
    client = sdk._client
    sdk.close()
    assert client.closed


@pytest.mark.parametrize(
    "values",
    [
        {"options": {}},
        {"options": {"project": "x"}},
        {"options": {"project": "test-project", "endpoint_url": "https://unsafe"}},
        {"options": {"project": "test-project"}, "credential_refs": {"private_key": "secret"}},
    ],
)
def test_unsupported_identity_or_endpoint_is_rejected_offline(values):
    from gmldf.core.config import ConnectionSpec
    from gmldf.data_io.gcs import validate_connection

    with pytest.raises(ConfigError):
        validate_connection(ConnectionSpec.model_validate(values))


def test_oversized_put_or_noncanonical_version_rejects_before_http():
    sdk, http = store([])
    with pytest.raises(ObjectStoreError):
        sdk.put(
            URI,
            io.BytesIO(),
            size=8 * 1024**2 + 1,
            if_absent=True,
            expected_version=None,
            expected_etag=None,
        )
    for version in ["0", "01", "-1", "1;DROP", str(2**64)]:
        with pytest.raises(ConfigError):
            sdk.stat(URI, version=version)
    assert not http.calls
    sdk.close()


def test_execution_selects_planned_gcs_providers_before_cloud_access(monkeypatch, tmp_path):
    from test_object_formats import options
    from test_object_store import context

    from gmldf.core.config import validate_config
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.gcs import GCSReader, GCSWriter
    from gmldf.execution.local import _providers

    def forbidden(*args, **kwargs):
        pytest.fail("unverified GCS provider accessed credentials or SDK")

    monkeypatch.setattr("google.cloud.storage.Client", forbidden)
    config = validate_config(
        {
            "schema_version": 1,
            "name": "gcs",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {"gcp": {"options": {"project": "test-project"}}},
            "sources": [
                {
                    "id": "raw",
                    "connector": "gcs",
                    "connection": "gcp",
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
                    "connector": "gcs",
                    "connection": "gcp",
                    "format": "parquet",
                    "location": URI + ".parquet",
                    "options": options("parquet", write=True),
                }
            ],
        }
    )
    providers = _providers(config)
    assert isinstance(providers.readers["gcs"], GCSReader) and isinstance(
        providers.writers["gcs"], GCSWriter
    )
    with pytest.raises(FrameworkError) as error:
        providers.readers["gcs"].read(config.sources[0], context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert all(cap.status == "planned" for cap in providers.readers["gcs"].capabilities)
