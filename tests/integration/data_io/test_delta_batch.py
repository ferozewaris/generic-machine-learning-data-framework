"""Real pinned local Spark/Delta acceptance; no cloud storage claim."""

import json

import pytest

from gmldf.core.config import OutputSpec, SourceSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure

pytestmark = pytest.mark.integration


def context(tmp_path, spark, run_id="write"):
    return RunContext(
        identity=RunIdentity(
            run_id=run_id,
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        engine_session=spark,
    )


def dataset(spark, rows):
    return DatasetRef(
        id="raw",
        engine="spark",
        materialization="table",
        columns=[ColumnSpec(name="ID", dtype="int64"), ColumnSpec(name="LABEL", dtype="string")],
    ).with_handle(spark.createDataFrame(rows, "ID long, LABEL string"))


def test_native_versioned_read_and_create_protection(delta_spark, tmp_path):
    from gmldf.data_io.delta import read_delta, write_delta

    ctx = context(tmp_path, delta_spark)
    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    receipt = write_delta(dataset(delta_spark, [(1, "λ"), (2, None)]), sink, ctx)
    commit = json.loads(receipt.commit_id)
    assert receipt.commit_status == "committed" and commit["version"] == 0
    source = SourceSpec(
        id="raw",
        connector="delta",
        location=sink.location,
        columns={"ID": "int64", "LABEL": "string"},
        options={"version": 0},
    )
    result = read_delta(source, ctx)
    assert result.engine == "spark" and result.row_count is None
    assert sorted((r.ID, r.LABEL) for r in result.handle.collect()) == [(1, "λ"), (2, None)]
    assert json.loads(result.source_version)["table_id"] == commit["table_id"]
    with pytest.raises(WriteFailure):
        write_delta(dataset(delta_spark, [(3, "other")]), sink, ctx)
    assert delta_spark.read.format("delta").load(sink.location).count() == 2
    assert not delta_spark.sparkContext._jsc.sc().isStopped()


@pytest.mark.parametrize(
    "mode,expected", [("append", [(1, "first"), (2, "next")]), ("overwrite", [(2, "next")])]
)
def test_explicit_bounded_write_modes_reconcile_exact_replay_and_reject_changed_payload(
    delta_spark, tmp_path, mode, expected
):
    from gmldf.data_io.delta import write_delta

    ctx = context(tmp_path, delta_spark, "create")
    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    first = write_delta(dataset(delta_spark, [(1, "first")]), sink, ctx)
    sink = sink.model_copy(
        update={
            "mode": mode,
            "options": {
                "expected_table_id": json.loads(first.commit_id)["table_id"],
                "max_rows": 10,
                "max_bytes": 10000,
            },
        }
    )
    ctx = context(tmp_path, delta_spark, mode)
    changed = dataset(delta_spark, [(2, "next")])
    receipt = write_delta(changed, sink, ctx)
    again = write_delta(changed, sink, ctx)
    assert receipt.commit_id == again.commit_id
    with pytest.raises(WriteFailure) as error:
        write_delta(dataset(delta_spark, [(3, "different")]), sink, ctx)
    assert error.value.receipt.commit_status == "not_committed"
    assert (
        sorted(
            (r.ID, r.LABEL) for r in delta_spark.read.format("delta").load(sink.location).collect()
        )
        == expected
    )


def test_append_lost_ack_reconciles_without_duplicating_rows(delta_spark, tmp_path, monkeypatch):
    from pyspark.sql.readwriter import DataFrameWriter

    from gmldf.data_io.delta import write_delta

    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    first = write_delta(
        dataset(delta_spark, [(1, "first")]), sink, context(tmp_path, delta_spark, "create")
    )
    sink = sink.model_copy(
        update={
            "mode": "append",
            "options": {
                "expected_table_id": json.loads(first.commit_id)["table_id"],
                "max_rows": 10,
                "max_bytes": 10000,
            },
        }
    )
    original = DataFrameWriter.save

    def lost_ack(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise ConnectionError("injected after actual Delta commit")

    ctx = context(tmp_path, delta_spark, "append")
    with monkeypatch.context() as patch:
        patch.setattr(DataFrameWriter, "save", lost_ack)
        with pytest.raises(WriteFailure) as error:
            write_delta(dataset(delta_spark, [(2, "next")]), sink, ctx)
        assert error.value.receipt.commit_status == "unknown"
    receipt = write_delta(dataset(delta_spark, [(2, "next")]), sink, ctx)
    assert receipt.commit_status == "committed"
    assert delta_spark.read.format("delta").load(sink.location).count() == 2


def test_declared_native_types_roundtrip_without_driver_conversion(delta_spark, tmp_path):
    from datetime import date, datetime

    from gmldf.data_io.delta import read_delta, write_delta

    declared = {
        "ID": "int64",
        "VALUE": "float64",
        "FLAG": "boolean",
        "LABEL": "string",
        "DAY": "date",
        "WHEN": "timestamp",
    }
    rows = [
        (1, 1.25, True, "λ", date(2026, 1, 1), datetime(2026, 1, 1, 12, 30, 45, 123456)),
        (2, None, None, None, None, None),
    ]
    frame = delta_spark.createDataFrame(
        rows, "ID long, VALUE double, FLAG boolean, LABEL string, DAY date, WHEN timestamp"
    )
    ref = DatasetRef(
        id="raw",
        engine="spark",
        materialization="table",
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in declared.items()],
    ).with_handle(frame)
    ctx = context(tmp_path, delta_spark)
    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    write_delta(ref, sink, ctx)
    source = SourceSpec(
        id="raw",
        connector="delta",
        location=sink.location,
        columns=declared,
        options={"version": 0},
    )
    result = read_delta(source, ctx)
    assert sorted(tuple(row) for row in result.handle.collect()) == rows


def test_bounded_append_overflow_does_not_commit(delta_spark, tmp_path):
    from gmldf.data_io.delta import write_delta

    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    created = write_delta(
        dataset(delta_spark, [(1, "first")]), sink, context(tmp_path, delta_spark, "create")
    )
    sink = sink.model_copy(
        update={
            "mode": "append",
            "options": {
                "expected_table_id": json.loads(created.commit_id)["table_id"],
                "max_rows": 1,
                "max_bytes": 10000,
            },
        }
    )
    with pytest.raises(WriteFailure) as error:
        write_delta(
            dataset(delta_spark, [(2, "next"), (3, "overflow")]),
            sink,
            context(tmp_path, delta_spark, "append"),
        )
    assert (
        error.value.error.code == "RESOURCE_LIMIT"
        and error.value.receipt.commit_status == "not_committed"
    )
    assert delta_spark.read.format("delta").load(sink.location).count() == 1
