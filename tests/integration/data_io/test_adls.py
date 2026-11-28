"""Opt-in Azure evidence; requires an explicitly approved disposable existing prefix."""

import os
from uuid import uuid4

import pandas as pd
import pytest

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.adls import ADLS_SEMANTICS, make_store, parse_adls_uri
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_formats import read_object_frame, write_object_frame

pytestmark = pytest.mark.integration


@pytest.fixture
def storage():
    prefix = os.environ.get("GMLDF_TEST_ADLS_PREFIX")
    if os.environ.get("GMLDF_TEST_ADLS_APPROVED") != "1" or not prefix:
        pytest.fail("explicit approval and an existing disposable ADLS prefix are required")
    account, _, _ = parse_adls_uri(prefix)
    uri = prefix.rstrip("/") + "/" + uuid4().hex
    connection = ConnectionSpec(options={"account_name": account})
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
            from azure.core import MatchConditions

            _, container, key = parse_adls_uri(uri)
            store._service.get_blob_client(container, key).delete_blob(
                etag=info.etag,
                match_condition=MatchConditions.IfNotModified,
                retry_total=0,
                timeout=10,
            )
        store.close()


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_adls_round_trip_absence_and_stale_etag(storage, tmp_path, format):
    uri, connection, store = storage
    context = RunContext(
        identity=RunIdentity(
            run_id="live_adls",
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
        connector="adls",
        format=format,
        location=uri,
        options={
            **limits,
            "format_options": {} if format == "parquet" else {**framing, "null_value": "NULL"},
        },
    )
    receipt = write_object_frame(make_store, connection, dataset, sink, context, ADLS_SEMANTICS)
    assert receipt.commit_status == "committed"
    source = SourceSpec(
        id="loaded",
        connector="adls",
        format=format,
        location=uri,
        columns={"value": "int64"},
        options={
            **limits,
            "format_options": {} if format == "parquet" else {**framing, "null_values": ["NULL"]},
        },
    )
    loaded = read_object_frame(make_store, connection, source, context, ADLS_SEMANTICS)
    pd.testing.assert_frame_equal(loaded.handle, frame)
    assert loaded.source_version is not None
    with pytest.raises(WriteFailure) as duplicate:
        write_object_frame(make_store, connection, dataset, sink, context, ADLS_SEMANTICS)
    assert duplicate.value.receipt.commit_status == "not_committed"
    current = store.stat(uri)
    with pytest.raises(FrameworkError):
        store.open(current.model_copy(update={"etag": '"stale"'}), consistency="etag")
    with pytest.raises(FrameworkError):
        store.stat(uri, version="gmldf-missing-version")
    opened = store.open(current, consistency="etag")
    try:
        assert len(opened.body.read()) == current.size
    finally:
        opened.body.close()
