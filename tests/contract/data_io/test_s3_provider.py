"""Offline provider guards and owned SDK construction; no AWS service calls."""

import boto3
import pytest
from test_object_formats import options
from test_object_store import context

from gmldf.core.config import ConfigError, ConnectionSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import Secret
from gmldf.data_io.s3 import S3Reader, S3Writer, make_store, validate_connection


@pytest.mark.parametrize(
    "connection",
    [
        ConnectionSpec(options={"endpoint_url": "https://unverified.example"}),
        ConnectionSpec(options={"region_name": 1}),
        ConnectionSpec(credential_refs={"access_key_id": "key"}),
        ConnectionSpec(credential_refs={"session_token": "token"}),
        ConnectionSpec(credential_refs={"password": "password"}),
    ],
)
def test_connection_rejects_unbounded_or_partial_credentials(connection):
    with pytest.raises(ConfigError):
        validate_connection(connection)


def test_identity_and_explicit_secret_references_validate_offline():
    validate_connection(ConnectionSpec())
    validate_connection(
        ConnectionSpec(
            options={"region_name": "us-east-1"},
            credential_refs={
                "access_key_id": "key",
                "secret_access_key": "secret",
                "session_token": "token",
            },
        )
    )


def test_factory_owns_client_and_configures_finite_calls_without_retries(monkeypatch):
    calls = []

    class Client:
        closed = False

        def close(self):
            self.closed = True

    client = Client()

    def create(session, service, **kwargs):
        calls.append((service, kwargs))
        client.meta = type("Meta", (), {"config": kwargs["config"]})()
        return client

    monkeypatch.setattr(boto3.session.Session, "client", create)
    store = make_store(
        {"region_name": "us-east-1"},
        {"access_key_id": Secret("test-key"), "secret_access_key": Secret("test-secret")},
        timeout_seconds=2.5,
    )
    service, kwargs = calls[0]
    assert service == "s3" and kwargs["region_name"] == "us-east-1"
    assert kwargs["aws_access_key_id"] == "test-key"
    assert kwargs["aws_secret_access_key"] == "test-secret"
    assert kwargs["config"].connect_timeout == kwargs["config"].read_timeout == 2.5
    assert kwargs["config"].retries["total_max_attempts"] == 1
    store.close()
    assert client.closed


def test_unverified_provider_fails_before_secret_or_sdk_access(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unverified provider accessed identity or network")

    monkeypatch.setattr(boto3.session.Session, "client", forbidden)
    ctx = context(tmp_path, credential_resolver=forbidden)
    connection = ConnectionSpec(
        credential_refs={"access_key_id": "key", "secret_access_key": "secret"}
    )
    reader, writer = S3Reader({"aws": connection}), S3Writer({"aws": connection})
    assert all(cap.status == "planned" for cap in (*reader.capabilities, *writer.capabilities))
    source = SourceSpec(
        id="raw",
        connector="s3",
        connection="aws",
        format="csv",
        location="s3://isolated-bucket/data.csv",
        columns={"value": "int64"},
        options=options("csv"),
    )
    with pytest.raises(FrameworkError) as failure:
        reader.read(source, ctx)
    assert failure.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_execution_selects_s3_provider_without_constructing_sdk(monkeypatch):
    from gmldf.core.config import validate_config
    from gmldf.execution.local import _providers

    def forbidden(*args, **kwargs):
        pytest.fail("provider selection touched SDK")

    monkeypatch.setattr(boto3.session.Session, "client", forbidden)
    config = validate_config(
        {
            "schema_version": 1,
            "name": "s3copy",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "sources": [
                {
                    "id": "raw",
                    "connector": "s3",
                    "connection": "aws",
                    "format": "csv",
                    "location": "s3://isolated-bucket/raw.csv",
                    "columns": {"value": "int64"},
                    "options": options("csv"),
                }
            ],
            "connections": {"aws": {}},
            "outputs": [
                {
                    "id": "copy",
                    "dataset": "raw",
                    "connector": "s3",
                    "connection": "aws",
                    "format": "parquet",
                    "location": "s3://isolated-bucket/copy.parquet",
                    "options": options("parquet", write=True),
                }
            ],
        }
    )
    providers = _providers(config)
    assert isinstance(providers.readers["s3"], S3Reader)
    assert isinstance(providers.writers["s3"], S3Writer)
