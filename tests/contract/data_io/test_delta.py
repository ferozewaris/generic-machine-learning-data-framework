"""Offline Delta option/path checks do not import Spark or contact a filesystem backend."""

import pytest

from gmldf.core.config import ConfigError, OutputSpec, SourceSpec


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "expected_table_id": "bad",
            "max_rows": 10,
            "max_bytes": 1000,
            "keys": ["ID"],
            "duplicate_keys": "error",
        },
        {
            "expected_table_id": "12345678-1234-5678-1234-567812345678",
            "max_rows": 10,
            "max_bytes": 1000,
            "keys": [],
            "duplicate_keys": "error",
        },
        {
            "expected_table_id": "12345678-1234-5678-1234-567812345678",
            "max_rows": 10,
            "max_bytes": 1000,
            "keys": ["ID", "ID"],
            "duplicate_keys": "error",
        },
        {
            "expected_table_id": "12345678-1234-5678-1234-567812345678",
            "max_rows": 10,
            "max_bytes": 1000,
            "keys": ["ID"],
            "duplicate_keys": "first",
        },
    ],
)
def test_upsert_requires_existing_table_bounds_and_unique_keys_with_explicit_policy(
    tmp_path, options
):
    from gmldf.data_io.delta import validate_sink

    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="delta",
        location=(tmp_path / "table").as_uri(),
        mode="upsert",
        options=options,
    )
    with pytest.raises(ConfigError):
        validate_sink(sink)


def test_declared_unsupported_read_type_rejects_offline(tmp_path):
    from gmldf.data_io.delta import validate_source

    source = SourceSpec(
        id="raw",
        connector="delta",
        location=(tmp_path / "table").as_uri(),
        columns={"ID": "decimal"},
        options={"version": 0},
    )
    with pytest.raises(ConfigError):
        validate_source(source)


def test_delta_providers_require_a_compatible_supplied_host_context(tmp_path):
    from test_object_store import context

    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.delta import DeltaReader, DeltaWriter

    reader, writer = DeltaReader(), DeltaWriter()
    source = SourceSpec(
        id="raw",
        connector="delta",
        location=(tmp_path / "table").as_uri(),
        columns={"ID": "int64"},
        options={"version": 0},
    )
    sink = OutputSpec(
        id="out", dataset="raw", connector="delta", location=(tmp_path / "out").as_uri()
    )
    for provider, spec in ((reader, source), (writer, sink)):
        with pytest.raises(FrameworkError) as error:
            provider.validate(
                spec,
                context(tmp_path, allowed_capabilities=[cap.id for cap in provider.capabilities]),
            )
        assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


@pytest.mark.parametrize("engine", ["pandas", "polars", "duckdb"])
def test_other_engines_reject_delta_output_before_data_access(tmp_path, engine):
    from gmldf import HostContext, run
    from gmldf.core.errors import FrameworkError

    config = {
        "schema_version": 1,
        "name": "unsupported_delta",
        "kind": "data",
        "engine": engine,
        "execution": {"profile": "local"},
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": str(tmp_path / "absent.csv"),
                "columns": {"ID": "int64"},
                "options": {"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "out",
                "dataset": "raw",
                "connector": "delta",
                "location": (tmp_path / "table").as_uri(),
            }
        ],
    }
    with pytest.raises(FrameworkError) as error:
        run(config, context=HostContext(output_dir=tmp_path / "runs"))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert not (tmp_path / "table").exists() and not (tmp_path / "runs").exists()
