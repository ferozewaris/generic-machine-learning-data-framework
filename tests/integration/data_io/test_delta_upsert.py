"""Real native Delta merge, explicit keys, transaction replay and caller-session ownership."""

import json

import pytest
from test_delta_batch import context, dataset

from gmldf.core.config import OutputSpec
from gmldf.data_io.base import WriteFailure

pytestmark = pytest.mark.integration


def setup_table(spark, tmp_path):
    from gmldf.data_io.delta import write_delta

    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    first = write_delta(dataset(spark, [(1, "first")]), sink, context(tmp_path, spark, "create"))
    return sink.model_copy(
        update={
            "mode": "upsert",
            "options": {
                "expected_table_id": json.loads(first.commit_id)["table_id"],
                "max_rows": 10,
                "max_bytes": 10000,
                "keys": ["ID"],
                "duplicate_keys": "error",
            },
        }
    )


def test_merge_replays_exactly_and_rejects_changed_identity_without_mutating_caller(
    delta_spark, tmp_path
):
    from gmldf.data_io.delta import write_delta

    sink = setup_table(delta_spark, tmp_path)
    ctx = context(tmp_path, delta_spark, "merge")
    before = delta_spark.conf.get("spark.databricks.delta.commitInfo.userMetadata", "unset")
    batch = dataset(delta_spark, [(1, "updated"), (2, "λ")])
    receipt = write_delta(batch, sink, ctx)
    again = write_delta(batch, sink, ctx)
    assert receipt.commit_status == "committed" and receipt.commit_id == again.commit_id
    assert receipt.row_count == 2
    with pytest.raises(WriteFailure) as error:
        write_delta(dataset(delta_spark, [(1, "different")]), sink, ctx)
    assert error.value.receipt.commit_status == "not_committed"
    assert sorted(
        (r.ID, r.LABEL) for r in delta_spark.read.format("delta").load(sink.location).collect()
    ) == [(1, "updated"), (2, "λ")]
    assert delta_spark.conf.get("spark.databricks.delta.commitInfo.userMetadata", "unset") == before
    assert delta_spark.conf.get("spark.databricks.delta.write.txnAppId", "unset") == "unset"
    assert not delta_spark.sparkContext._jsc.sc().isStopped()


@pytest.mark.parametrize("rows", [[(None, "bad")], [(2, "a"), (2, "b")]])
def test_null_and_duplicate_source_keys_reject_before_commit(delta_spark, tmp_path, rows):
    from gmldf.data_io.delta import write_delta

    sink = setup_table(delta_spark, tmp_path)
    with pytest.raises(WriteFailure) as error:
        write_delta(dataset(delta_spark, rows), sink, context(tmp_path, delta_spark, "merge"))
    assert error.value.receipt.commit_status == "not_committed"
    assert delta_spark.read.format("delta").load(sink.location).count() == 1


def test_lost_merge_ack_is_reconciled_from_real_committed_history(
    delta_spark, tmp_path, monkeypatch
):
    from delta.tables import DeltaMergeBuilder

    from gmldf.data_io.delta import write_delta

    sink = setup_table(delta_spark, tmp_path)
    ctx = context(tmp_path, delta_spark, "merge")
    original = DeltaMergeBuilder.execute

    def lost_ack(self):
        original(self)
        raise ConnectionError("injected after native merge acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(DeltaMergeBuilder, "execute", lost_ack)
        with pytest.raises(WriteFailure) as error:
            write_delta(dataset(delta_spark, [(2, "next")]), sink, ctx)
        assert error.value.receipt.commit_status == "unknown"
    result = write_delta(dataset(delta_spark, [(2, "next")]), sink, ctx)
    assert result.commit_status == "committed"
    assert delta_spark.read.format("delta").load(sink.location).count() == 2


def test_a_key_named_count_is_valid(delta_spark, tmp_path):
    from gmldf.core.types import ColumnSpec
    from gmldf.data_io.delta import write_delta

    def renamed(rows):
        original = dataset(delta_spark, rows)
        return original.model_copy(
            update={
                "columns": [
                    ColumnSpec(name="count", dtype="int64"),
                    ColumnSpec(name="LABEL", dtype="string"),
                ]
            }
        ).with_handle(original.handle.withColumnRenamed("ID", "count"))

    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    created = write_delta(renamed([(1, "first")]), sink, context(tmp_path, delta_spark, "create"))
    sink = sink.model_copy(
        update={
            "mode": "upsert",
            "options": {
                "expected_table_id": json.loads(created.commit_id)["table_id"],
                "max_rows": 10,
                "max_bytes": 10000,
                "keys": ["count"],
                "duplicate_keys": "error",
            },
        }
    )
    result = write_delta(renamed([(2, "next")]), sink, context(tmp_path, delta_spark, "merge"))
    assert result.commit_status == "committed" and result.row_count == 1


@pytest.mark.parametrize("rows", [[(None, "bad")], [(1, "a"), (1, "b")]])
def test_invalid_target_keys_reject_before_merge(delta_spark, tmp_path, rows):
    from gmldf.data_io.delta import write_delta

    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "table").as_uri()
    )
    created = write_delta(
        dataset(delta_spark, rows), sink, context(tmp_path, delta_spark, "create")
    )
    sink = sink.model_copy(
        update={
            "mode": "upsert",
            "options": {
                "expected_table_id": json.loads(created.commit_id)["table_id"],
                "max_rows": 10,
                "max_bytes": 10000,
                "keys": ["ID"],
                "duplicate_keys": "error",
            },
        }
    )
    with pytest.raises(WriteFailure) as error:
        write_delta(
            dataset(delta_spark, [(2, "next")]), sink, context(tmp_path, delta_spark, "merge")
        )
    assert error.value.receipt.commit_status == "not_committed"
