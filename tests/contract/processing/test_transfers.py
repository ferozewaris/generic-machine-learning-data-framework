from datetime import datetime, timezone

import pandas as pd
import polars as pl
import pytest

from gmldf.core.config import ConfigError, TransferSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity


def context(provider, events=None):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in provider.capabilities],
        event_recorder=events,
    )


def spec(**updates):
    return TransferSpec(
        enabled=True,
        source_engine="polars",
        target_engine="pandas",
        max_rows=10,
        max_bytes=10000,
        **updates,
    )


def dataset(frame):
    types = {pl.Int64: "int64", pl.Float64: "float64", pl.String: "string", pl.Boolean: "boolean"}
    return DatasetRef(
        id="raw",
        engine="polars",
        materialization="memory",
        columns=[
            ColumnSpec(name=n, dtype=types.get(t, "timestamp")) for n, t in frame.schema.items()
        ],
        row_count=frame.height,
        source_version="sha256:" + "b" * 64,
    ).with_handle(frame)


def test_transfer_preserves_values_precision_schema_and_records_materialization():
    from gmldf.processing.transfers import LocalTransfer

    frame = pl.DataFrame(
        {
            "big": pl.Series([2**60 + 1, None], dtype=pl.Int64),
            "text": ["λ", None],
            "value": [1.0, None],
            "flag": [True, None],
            "time": [datetime(2024, 1, 1, tzinfo=timezone.utc), None],
        }
    )
    source = dataset(frame)
    events = []
    provider = LocalTransfer()
    result = provider.transfer(source, spec(), context(provider, events.append))
    assert result.engine == "pandas" and result.materialization == "memory"
    assert result.columns == source.columns and result.source_version == source.source_version
    assert result.row_count == 2 and result.handle.loc[0, "big"] == 2**60 + 1
    assert result.handle.loc[0, "text"] == "λ" and result.handle.loc[0, "flag"]
    assert result.handle.loc[0, "time"] == pd.Timestamp("2024-01-01", tz="UTC")
    assert result.handle.iloc[1].isna().all()
    assert source.handle is frame and frame.height == 2
    assert events[-1].stage_id == "materialization" and events[-1].engine == "pandas"
    assert events[-1].dataset_versions["raw"] is not None


@pytest.mark.parametrize(
    "values",
    [
        {"enabled": False},
        {"enabled": True, "source_engine": "polars", "target_engine": "pandas", "max_rows": 1},
        {
            "enabled": True,
            "source_engine": "spark",
            "target_engine": "pandas",
            "max_rows": 1,
            "max_bytes": 100,
        },
        {
            "enabled": True,
            "source_engine": "duckdb",
            "target_engine": "pandas",
            "max_rows": 1,
            "max_bytes": 100,
        },
        {
            "enabled": True,
            "source_engine": "polars",
            "target_engine": "polars",
            "max_rows": 1,
            "max_bytes": 100,
        },
    ],
)
def test_disabled_unbounded_or_unlisted_routes_never_access_handle(values):
    from gmldf.processing.transfers import LocalTransfer

    provider = LocalTransfer()
    source = DatasetRef(
        id="raw",
        engine=values.get("source_engine", "polars"),
        materialization="table",
        columns=[],
        row_count=None,
    ).with_handle(object())
    with pytest.raises((FrameworkError, ConfigError)):
        provider.transfer(source, TransferSpec(**values), context(provider))


@pytest.mark.parametrize("rows,bytes_limit", [(1, 10000), (10, 1)])
def test_actual_local_bounds_reject_before_arrow_export(monkeypatch, rows, bytes_limit):
    from gmldf.processing.transfers import LocalTransfer

    provider = LocalTransfer()
    source = dataset(pl.DataFrame({"text": ["x" * 100, "y"]}))

    def forbidden(*args, **kwargs):
        raise AssertionError("export_before_limits")

    monkeypatch.setattr(pl.DataFrame, "to_arrow", forbidden)
    bounds = TransferSpec(
        enabled=True,
        source_engine="polars",
        target_engine="pandas",
        max_rows=rows,
        max_bytes=bytes_limit,
    )
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        provider.transfer(source, bounds, context(provider))


def test_arrow_logical_bytes_are_checked_before_pandas_materialization():
    from gmldf.processing.transfers import LocalTransfer

    provider = LocalTransfer()
    source = dataset(pl.DataFrame({"text": ["x"]}))
    assert source.handle.to_arrow().nbytes > source.handle.estimated_size()
    bounds = TransferSpec(
        enabled=True,
        source_engine="polars",
        target_engine="pandas",
        max_rows=1,
        max_bytes=source.handle.estimated_size(),
    )
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        provider.transfer(source, bounds, context(provider))


def test_empty_transfer_keeps_explicit_schema():
    from gmldf.processing.transfers import LocalTransfer

    provider = LocalTransfer()
    source = dataset(pl.DataFrame(schema={"x": pl.Int64, "text": pl.String}))
    result = provider.transfer(source, spec(), context(provider))
    assert result.handle.empty and str(result.handle["x"].dtype) == "Int64"
    assert result.columns == source.columns and result.row_count == 0


def test_transfer_checks_policy_before_export(monkeypatch):
    from gmldf.processing.transfers import LocalTransfer

    provider = LocalTransfer()
    source = dataset(pl.DataFrame({"x": [1]}))

    def forbidden(*args, **kwargs):
        raise AssertionError("export_before_policy")

    monkeypatch.setattr(pl.DataFrame, "to_arrow", forbidden)
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        provider.transfer(
            source, spec(), context(provider).model_copy(update={"allowed_capabilities": []})
        )
