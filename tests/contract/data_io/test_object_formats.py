"""Codec/storage composition contracts; all storage here is fake."""

import io
import json

import pandas as pd
import pytest
from test_object_store import Store, context

from gmldf.core.config import ConnectionSpec, OutputSpec, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_formats import read_object_frame, write_object_frame

URI = "s3://isolated-bucket/data"


class OwnedStore(Store):
    def __init__(self, payload=None):
        super().__init__(payload)
        self.closed = False

    def close(self):
        self.closed = True


def frame():
    return pd.DataFrame(
        {
            "value": pd.Series([1, None, 3], dtype="Int64"),
            "label": pd.Series(["a", None, "λ"], dtype="string"),
        }
    )


def assert_logical_frame(actual):
    assert str(actual["value"].dtype) == "Int64"
    assert isinstance(actual["label"].dtype, pd.StringDtype)
    expected = frame()
    # String storage is a codec detail; preserve its logical type and null/value semantics.
    dtype = pd.StringDtype(storage="python")
    pd.testing.assert_frame_equal(
        actual.astype({"label": dtype}), expected.astype({"label": dtype})
    )


def options(format, write=False, **limits):
    return {
        "max_bytes": 100000,
        "max_rows": 10,
        "format_options": (
            {}
            if format == "parquet"
            else {
                "encoding": "utf-8",
                "delimiter": ",",
                "null_value" if write else "null_values": "NULL" if write else ["NULL"],
            }
        ),
        **limits,
    }


def source(format, **limits):
    return SourceSpec(
        id="raw",
        connector="s3",
        location=URI,
        format=format,
        columns={"value": "int64", "label": "string"},
        options=options(format, **limits),
    )


def sink(format, **limits):
    return OutputSpec(
        id="result",
        dataset="raw",
        connector="s3",
        location=URI,
        format=format,
        options=options(format, write=True, **limits),
    )


def dataset():
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=3,
        source_version="source-v1",
        columns=[ColumnSpec(name="value", dtype="int64"), ColumnSpec(name="label", dtype="string")],
    ).with_handle(frame())


def encoded(format):
    stream = io.BytesIO()
    if format == "csv":
        frame().to_csv(stream, index=False, na_rep="NULL")
    else:
        frame().to_parquet(stream, index=False)
    return stream.getvalue()


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_object_read_preserves_schema_values_and_native_snapshot_metadata(tmp_path, format):
    store = OwnedStore(encoded(format))
    result = read_object_frame(
        lambda *args, **kwargs: store,
        ConnectionSpec(),
        source(format),
        context(tmp_path),
        store.semantics,
    )
    assert_logical_frame(result.handle)
    assert result.source_uri == URI and result.row_count == 3
    assert json.loads(result.source_version)["version"] == "v1"
    assert store.closed and all(body.closed for body in store.bodies)
    assert [c.dtype for c in result.columns] == ["int64", "string"]


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_object_write_serializes_before_publish_and_returns_only_remote_receipt(tmp_path, format):
    store = OwnedStore()
    receipt = write_object_frame(
        lambda *args, **kwargs: store,
        ConnectionSpec(),
        dataset(),
        sink(format),
        context(tmp_path),
        store.semantics,
    )
    assert receipt.destination == URI and receipt.commit_status == "committed"
    assert receipt.row_count == 3 and receipt.source_version == "source-v1" and store.closed
    if format == "csv":
        actual = pd.read_csv(
            io.BytesIO(store.payload),
            dtype={"value": "Int64", "label": "string"},
            keep_default_na=False,
            na_values=["NULL"],
        )
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        physical = pq.read_schema(io.BytesIO(store.payload))
        assert pa.types.is_int64(physical.field("value").type)
        assert pa.types.is_string(physical.field("label").type) or pa.types.is_large_string(
            physical.field("label").type
        )
        actual = pd.read_parquet(io.BytesIO(store.payload), dtype_backend="numpy_nullable")
    assert_logical_frame(actual)


@pytest.mark.parametrize("format", ["csv", "parquet"])
def test_object_row_limit_rejects_before_native_dataframe_materialization(
    tmp_path, format, monkeypatch
):
    from gmldf.data_io.csv import PandasCSVReader
    from gmldf.data_io.parquet import PandasParquetReader

    def forbidden(*args, **kwargs):
        raise AssertionError("materialized too many rows")

    monkeypatch.setattr(
        PandasCSVReader if format == "csv" else PandasParquetReader, "read", forbidden
    )
    store = OwnedStore(encoded(format))
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        read_object_frame(
            lambda *args, **kwargs: store,
            ConnectionSpec(),
            source(format, max_rows=2),
            context(tmp_path),
            store.semantics,
        )
    assert store.closed


@pytest.mark.parametrize("limit", ["rows", "bytes", "invalid_schema"])
def test_invalid_or_oversized_output_never_connects_to_storage(tmp_path, limit):
    calls = []
    data = dataset()
    output = sink(
        "csv",
        **({"max_rows": 2} if limit == "rows" else {"max_bytes": 1} if limit == "bytes" else {}),
    )
    if limit == "invalid_schema":
        data = data.model_copy(update={"columns": [ColumnSpec(name="wrong", dtype="int64")]})
    with pytest.raises(WriteFailure) as caught:
        write_object_frame(
            lambda *args, **kwargs: calls.append("client"),
            ConnectionSpec(),
            data,
            output,
            context(tmp_path),
            Store.semantics,
        )
    assert caught.value.receipt.destination == URI
    assert caught.value.receipt.commit_status == "not_committed" and calls == []


def test_remote_commit_evidence_survives_owned_client_close_failure(tmp_path):
    class BadClose(OwnedStore):
        def close(self):
            super().close()
            raise RuntimeError("PRIVATE-CLOSE-DETAIL")

    store = BadClose()
    with pytest.raises(WriteFailure) as caught:
        write_object_frame(
            lambda *args, **kwargs: store,
            ConnectionSpec(),
            dataset(),
            sink("csv"),
            context(tmp_path),
            store.semantics,
        )
    assert (
        caught.value.receipt.commit_status == "committed" and caught.value.receipt.commit_id == "v2"
    )
    assert "PRIVATE-CLOSE-DETAIL" not in str(caught.value)
