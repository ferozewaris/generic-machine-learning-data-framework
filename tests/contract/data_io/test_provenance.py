"""Public source-version evidence contains metadata only and marks missing snapshots explicitly."""

import json

import pytest
from pydantic import ValidationError

from gmldf import HostContext, run
from gmldf.core.types import RunIdentity, RunResult


def identity():
    return RunIdentity(
        run_id="run",
        attempt_id="attempt",
        config_digest="sha256:" + "a" * 64,
        code_version="test",
        environment={"python": "3.11"},
    )


def config(tmp_path):
    return {
        "schema_version": 1,
        "name": "provenance",
        "kind": "data",
        "engine": "pandas",
        "execution": {"profile": "local"},
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": str(tmp_path / "input.csv"),
                "columns": {"x": "int64", "label": "string"},
                "options": {"encoding": "utf-8", "delimiter": ",", "null_values": ["NULL"]},
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "out",
                "dataset": "raw",
                "connector": "csv",
                "location": str(tmp_path / "output.csv"),
                "options": {"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
            }
        ],
    }


def test_missing_source_evidence_keeps_legacy_manifest_shape_but_explicit_unknown_survives():
    assert "source_versions" not in RunResult(identity=identity(), status="pending").model_dump()
    result = RunResult(identity=identity(), status="pending", source_versions={"raw": None})
    assert RunResult.model_validate_json(result.model_dump_json()).source_versions == {"raw": None}


def test_source_version_diagnostics_redact_urls_and_nested_sensitive_json():
    result = RunResult(
        identity=identity(),
        status="pending",
        source_versions={
            "raw": "https://host/version?token=SENTINEL",
            "table": json.dumps({"version": 3, "password": "SENTINEL"}),
        },
    )
    assert "SENTINEL" not in result.model_dump_json()
    assert json.loads(result.source_versions["table"])["version"] == 3


def test_untrusted_snapshot_object_is_rejected_without_stringification():
    class Unknown:
        def __str__(self):
            pytest.fail("unknown source-version object was stringified")

        def __repr__(self):
            pytest.fail("unknown source-version object was represented")

    with pytest.raises(ValidationError):
        RunResult(identity=identity(), status="pending", source_versions={"raw": Unknown()})


def test_real_file_read_records_unversioned_source_without_business_rows(tmp_path):
    content = "x,label\n1,SENTINEL_BUSINESS\n".encode()
    (tmp_path / "input.csv").write_bytes(content)
    result = run(config(tmp_path), context=HostContext(run_id="run", output_dir=tmp_path / "runs"))
    assert result.source_versions == {"raw": None}
    persisted = json.loads((tmp_path / "runs/run/result.json").read_text())
    assert persisted["source_versions"] == result.source_versions
    assert "SENTINEL_BUSINESS" not in json.dumps(persisted)


@pytest.mark.parametrize(
    "version", [None, json.dumps({"consistency": "limited"}), "sha256:" + "b" * 64]
)
def test_unavailable_or_limited_snapshots_are_not_upgraded_to_checksums(
    tmp_path, monkeypatch, version
):
    from gmldf.data_io.csv import PandasCSVReader

    original = PandasCSVReader.read

    def read(self, source, context):
        return original(self, source, context).model_copy(update={"source_version": version})

    monkeypatch.setattr(PandasCSVReader, "read", read)
    (tmp_path / "input.csv").write_text("x,label\n1,a\n")
    result = run(config(tmp_path), context=HostContext(run_id="run", output_dir=tmp_path / "runs"))
    assert result.status == "succeeded" and "raw" in result.source_versions
    assert result.source_versions["raw"] == version


def test_malformed_provider_snapshot_fails_source_before_outputs(tmp_path, monkeypatch):
    from gmldf.data_io.csv import PandasCSVReader

    original = PandasCSVReader.read
    monkeypatch.setattr(
        PandasCSVReader,
        "read",
        lambda self, source, context: original(self, source, context).model_copy(
            update={"source_version": object()}
        ),
    )
    (tmp_path / "input.csv").write_text("x,label\n1,a\n")
    result = run(config(tmp_path), context=HostContext(run_id="run", output_dir=tmp_path / "runs"))
    assert result.status == "failed" and result.errors[0].code == "DATA_INVALID"
    assert result.source_versions == {} and not (tmp_path / "output.csv").exists()


def test_redacted_snapshot_cannot_reappear_in_write_receipts(tmp_path, monkeypatch):
    from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter

    original = PandasCSVReader.read
    monkeypatch.setattr(
        PandasCSVReader,
        "read",
        lambda self, source, context: original(self, source, context).model_copy(
            update={"source_version": "https://host/version?token=SENTINEL"}
        ),
    )
    original_write = PandasCSVWriter.write

    def write(self, dataset, sink, context):
        return original_write(self, dataset, sink, context).model_copy(
            update={"source_version": dataset.source_version}
        )

    monkeypatch.setattr(PandasCSVWriter, "write", write)
    (tmp_path / "input.csv").write_text("x,label\n1,a\n")
    result = run(config(tmp_path), context=HostContext(run_id="run", output_dir=tmp_path / "runs"))
    assert result.status == "succeeded"
    assert "SENTINEL" not in result.model_dump_json()
    assert result.writes[0].source_version == result.source_versions["raw"] == "[REDACTED]"
