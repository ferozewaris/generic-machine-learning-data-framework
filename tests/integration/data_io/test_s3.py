"""Opt-in AWS evidence; requires an explicitly approved disposable existing prefix."""

import os
from uuid import uuid4

import pandas as pd
import pytest

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_formats import read_object_frame, write_object_frame
from gmldf.data_io.s3 import S3_SEMANTICS, make_store, parse_s3_uri

pytestmark = pytest.mark.integration


@pytest.fixture
def storage():
    prefix = os.environ.get("GMLDF_TEST_S3_PREFIX")
    if os.environ.get("GMLDF_TEST_S3_APPROVED") != "1" or not prefix:
        pytest.fail("explicit approval and an existing disposable S3 prefix are required")
    bucket, _ = parse_s3_uri(prefix)
    region = os.environ.get("GMLDF_TEST_S3_REGION")
    if not region:
        pytest.fail("explicit approved S3 test region is required")
    uri = prefix.rstrip("/") + "/" + uuid4().hex
    connection = ConnectionSpec(options={"region_name": region})
    store = make_store(connection.options, {}, timeout_seconds=10)
    try:
        yield uri, connection, store
    finally:
        # Delete only versions created under this test's exact UUID key; never list a bucket.
        try:
            info = store.stat(uri)
        except FrameworkError:
            pass
        else:
            params = {"Bucket": bucket, "Key": parse_s3_uri(uri)[1]}
            if info.version is not None:
                params["VersionId"] = info.version
            store._client.delete_object(**params)
        store.close()


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_s3_round_trip_absence_and_stale_version(storage, tmp_path, format):
    uri, connection, store = storage
    context = RunContext(
        identity=RunIdentity(
            run_id="live_s3",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
    )
    frame = pd.DataFrame({"value": pd.Series([1, None, 3], dtype="Int64")})
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=[ColumnSpec(name="value", dtype="int64", nullable=True)],
    ).with_handle(frame)
    limits = {"max_bytes": 100000, "max_rows": 10, "timeout_seconds": 10}
    framing = {"encoding": "utf-8", "delimiter": ","}
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="s3",
        format=format,
        location=uri,
        options={
            **limits,
            "format_options": {} if format == "parquet" else {**framing, "null_value": "NULL"},
        },
    )
    receipt = write_object_frame(make_store, connection, dataset, sink, context, S3_SEMANTICS)
    assert receipt.commit_status == "committed"
    source = SourceSpec(
        id="loaded",
        connector="s3",
        format=format,
        location=uri,
        columns={"value": "int64"},
        options={
            **limits,
            "format_options": {} if format == "parquet" else {**framing, "null_values": ["NULL"]},
        },
    )
    loaded = read_object_frame(make_store, connection, source, context, S3_SEMANTICS)
    pd.testing.assert_frame_equal(loaded.handle, frame)
    assert loaded.source_version is not None
    with pytest.raises(WriteFailure) as duplicate:
        write_object_frame(make_store, connection, dataset, sink, context, S3_SEMANTICS)
    assert duplicate.value.receipt.commit_status == "not_committed"
    current = store.stat(uri)
    with pytest.raises(FrameworkError):
        store.open(current.model_copy(update={"etag": '"stale"'}), consistency="etag")
    with pytest.raises(FrameworkError):
        store.stat(uri, version="gmldf-missing-version")
    opened = store.open(current, consistency="version" if current.version else "etag")
    try:
        assert len(opened.body.read()) == current.size
    finally:
        opened.body.close()
