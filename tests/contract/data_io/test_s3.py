"""Native SDK request/error contracts; stubs do not establish AWS compatibility."""

import io

import boto3
import pytest
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.data_io.object_store import ObjectStoreError
from gmldf.data_io.s3 import S3Store, parse_s3_uri

URI = "s3://isolated-bucket/folder/data.csv"


@pytest.fixture
def sdk():
    client = boto3.session.Session().client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(retries={"total_max_attempts": 1}),
    )
    with Stubber(client) as stub:
        yield client, stub
        stub.assert_no_pending_responses()
    client.close()


@pytest.mark.parametrize(
    "uri,expected",
    [
        (URI, ("isolated-bucket", "folder/data.csv")),
        ("s3://isolated-bucket//leading%20key", ("isolated-bucket", "/leading key")),
        ("s3://isolated-bucket/%E6%95%B0%E6%8D%AE", ("isolated-bucket", "数据")),
    ],
)
def test_s3_keys_are_opaque_and_not_local_paths(uri, expected):
    assert parse_s3_uri(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "s3://isolated-bucket",
        "https://isolated-bucket/key",
        "s3://user:secret@bucket/key",
        "s3://isolated-bucket/key?versionId=v1",
        "s3://isolated-bucket/key#fragment",
        "s3://isolated-bucket/%FF",
        "s3://Invalid_Bucket/key",
    ],
)
def test_unsafe_or_unsupported_s3_locations_fail_before_sdk_access(uri):
    with pytest.raises(ConfigError):
        parse_s3_uri(uri)


def test_s3_head_and_get_pin_version_and_preserve_native_identity(sdk):
    client, stub = sdk
    metadata = {"ContentLength": 4, "VersionId": "v1", "ETag": '"e1"'}
    stub.add_response(
        "head_object",
        metadata,
        {"Bucket": "isolated-bucket", "Key": "folder/data.csv", "VersionId": "v1"},
    )
    body = StreamingBody(io.BytesIO(b"data"), 4)
    stub.add_response(
        "get_object",
        {**metadata, "Body": body},
        {
            "Bucket": "isolated-bucket",
            "Key": "folder/data.csv",
            "VersionId": "v1",
            "IfMatch": '"e1"',
        },
    )
    store = S3Store(client)
    selected = store.stat(URI, version="v1")
    opened = store.open(selected, consistency="version")
    try:
        assert opened.info == selected and opened.body.read() == b"data"
    finally:
        opened.body.close()


def test_unversioned_s3_null_version_uses_etag_condition(sdk):
    client, stub = sdk
    metadata = {"ContentLength": 4, "VersionId": "null", "ETag": '"e1"'}
    stub.add_response(
        "head_object", metadata, {"Bucket": "isolated-bucket", "Key": "folder/data.csv"}
    )
    stub.add_response(
        "get_object",
        {**metadata, "Body": StreamingBody(io.BytesIO(b"data"), 4)},
        {"Bucket": "isolated-bucket", "Key": "folder/data.csv", "IfMatch": '"e1"'},
    )
    store = S3Store(client)
    selected = store.stat(URI)
    assert selected.version is None
    opened = store.open(selected, consistency="etag")
    opened.body.close()


@pytest.mark.parametrize("absent", [True, False])
def test_s3_put_uses_atomic_create_or_explicit_compare_and_set(sdk, absent):
    client, stub = sdk
    params = {
        "Bucket": "isolated-bucket",
        "Key": "folder/data.csv",
        "Body": ANY,
        "ContentLength": 4,
        **({"IfNoneMatch": "*"} if absent else {"IfMatch": '"old"'}),
    }
    stub.add_response("put_object", {"VersionId": "v2", "ETag": '"new"'}, params)
    result = S3Store(client).put(
        URI,
        io.BytesIO(b"data"),
        size=4,
        if_absent=absent,
        expected_version=None,
        expected_etag=None if absent else '"old"',
    )
    assert result.version == "v2" and result.etag == '"new"' and result.size == 4


@pytest.mark.parametrize(
    "code,status,expected",
    [
        ("NoSuchKey", 404, "DATA_INVALID"),
        ("AccessDenied", 403, "AUTH_FAILED"),
        ("PreconditionFailed", 412, "DATA_INVALID"),
        ("InternalError", 500, "EXECUTION_FAILED"),
    ],
)
def test_s3_read_errors_are_distinct_and_do_not_expose_sdk_message(sdk, code, status, expected):
    client, stub = sdk
    stub.add_client_error(
        "head_object",
        service_error_code=code,
        service_message="PRIVATE-SDK-DETAIL",
        http_status_code=status,
        expected_params={"Bucket": "isolated-bucket", "Key": "folder/data.csv"},
    )
    with pytest.raises(FrameworkError, match=expected) as caught:
        S3Store(client).stat(URI)
    assert "PRIVATE-SDK-DETAIL" not in str(caught.value)


@pytest.mark.parametrize(
    "code,status,commit",
    [
        ("PreconditionFailed", 412, "not_committed"),
        ("AccessDenied", 403, "not_committed"),
        ("InternalError", 500, "unknown"),
        ("ConditionalRequestConflict", 409, "unknown"),
    ],
)
def test_s3_write_errors_preserve_commit_uncertainty_without_retries(sdk, code, status, commit):
    client, stub = sdk
    stub.add_client_error(
        "put_object",
        service_error_code=code,
        service_message="PRIVATE-SDK-DETAIL",
        http_status_code=status,
        expected_params={
            "Bucket": "isolated-bucket",
            "Key": "folder/data.csv",
            "Body": ANY,
            "ContentLength": 4,
            "IfNoneMatch": "*",
        },
    )
    with pytest.raises(ObjectStoreError) as caught:
        S3Store(client).put(
            URI,
            io.BytesIO(b"data"),
            size=4,
            if_absent=True,
            expected_version=None,
            expected_etag=None,
        )
    assert caught.value.commit_status == commit
    assert "PRIVATE-SDK-DETAIL" not in str(caught.value)
