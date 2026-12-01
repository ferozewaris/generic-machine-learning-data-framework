"""Real native recovery after a public workflow's lost Delta acknowledgement."""

import json

import pytest
from test_delta_batch import context, dataset

from gmldf import HostContext, run
from gmldf.core.config import OutputSpec, validate_config
from gmldf.core.types import RunContext
from gmldf.data_io.base import WriteFailure

pytestmark = pytest.mark.integration


def test_public_unknown_commit_has_snapshot_evidence_and_explicit_idempotent_recovery(
    delta_spark, tmp_path, monkeypatch
):
    from pyspark.sql.readwriter import DataFrameWriter

    from gmldf.data_io.delta import DeltaReader, DeltaWriter, write_delta

    source_path, target_path = (tmp_path / name for name in ("source", "target"))
    delta_spark.createDataFrame([(2, "next"), (3, "λ")], "ID long, LABEL string").write.format(
        "delta"
    ).save(str(source_path))
    sink = OutputSpec(id="out", dataset="raw", connector="delta", location=target_path.as_uri())
    created = write_delta(
        dataset(delta_spark, [(1, "first")]), sink, context(tmp_path, delta_spark, "create")
    )
    config = validate_config(
        {
            "schema_version": 1,
            "name": "recovery",
            "kind": "data",
            "engine": "spark",
            "execution": {"profile": "local"},
            "sources": [
                {
                    "id": "raw",
                    "connector": "delta",
                    "location": source_path.as_uri(),
                    "columns": {"ID": "int64", "LABEL": "string"},
                    "options": {"version": 0},
                }
            ],
            "steps": [],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "raw",
                    "connector": "delta",
                    "location": target_path.as_uri(),
                    "mode": "append",
                    "options": {
                        "expected_table_id": json.loads(created.commit_id)["table_id"],
                        "max_rows": 10,
                        "max_bytes": 10000,
                    },
                }
            ],
        }
    )
    original = DataFrameWriter.save

    def lost_ack(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise ConnectionError("injected after real Delta commit acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(DataFrameWriter, "save", lost_ack)
        failed = run(
            config,
            context=HostContext(
                run_id="recovery",
                output_dir=tmp_path / "runs",
                engine_session=delta_spark,
                session_engine="spark",
            ),
        )
    assert failed.status == "failed" and failed.writes[0].commit_status == "unknown"
    assert json.loads(failed.source_versions["raw"])["version"] == 0
    persisted = json.loads((tmp_path / "runs/recovery/result.json").read_text())
    assert (
        persisted["source_versions"] == failed.source_versions
        and persisted["writes"][0]["commit_status"] == "unknown"
    )
    explicit = RunContext(
        identity=failed.identity,
        artifact_root=(tmp_path / "runs/recovery").as_uri(),
        engine_session=delta_spark,
        allowed_capabilities=[
            cap.id for cap in (*DeltaReader.capabilities, *DeltaWriter.capabilities)
        ],
    )
    batch = DeltaReader().read(config.sources[0], explicit)
    recovered = DeltaWriter().write(batch, config.outputs[0], explicit)
    assert recovered.commit_status == "committed" and recovered.commit_id
    assert delta_spark.read.format("delta").load(str(target_path)).count() == 3
    changed = explicit.model_copy(
        update={
            "identity": explicit.identity.model_copy(update={"config_digest": "sha256:" + "b" * 64})
        }
    )
    with pytest.raises(WriteFailure) as error:
        DeltaWriter().write(batch, config.outputs[0], changed)
    assert error.value.receipt.commit_status == "not_committed"
    assert delta_spark.read.format("delta").load(str(target_path)).count() == 3
    # Explicit provider reconciliation does not rewrite the immutable failed workflow result.
    assert json.loads((tmp_path / "runs/recovery/result.json").read_text())["status"] == "failed"
