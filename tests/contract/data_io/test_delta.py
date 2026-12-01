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


def test_unverified_delta_providers_are_guarded_before_loading_optional_backends(tmp_path):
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
            provider.validate(spec, context(tmp_path))
        assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
