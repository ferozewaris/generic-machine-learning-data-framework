import pandas as pd
import pytest

from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.pandas import PandasEngine


def inputs(policy="null", **changes):
    frame = pd.DataFrame(
        {
            "group": ["a", "b"] * 3,
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                ],
                utc=True,
            ),
            "value": [1.0, 100.0, 2.0, 200.0, 3.0, 300.0],
        }
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=6,
        columns=[
            ColumnSpec(name=name, dtype=dtype)
            for name, dtype in {"group": "string", "date": "timestamp", "value": "float64"}.items()
        ],
    ).with_handle(frame)
    params = {
        "time_column": "date",
        "target": "value",
        "group_by": ["group"],
        "lags": [1],
        "rolling_windows": [2],
        "cutoff": "2024-01-03T00:00:00Z",
        "missing_history": policy,
        **changes,
    }
    step = StepSpec(id="features", operation="forecast_features", inputs=["raw"], params=params)
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in PandasEngine.capabilities],
    )
    return dataset, step, context


def test_features_are_strictly_past_causal_grouped_and_keep_signature_order():
    dataset, step, context = inputs()
    original = dataset.handle.copy(deep=True)
    first = PandasEngine().transform(dataset, [step], context)
    assert [c.name for c in first.columns] == [
        "group",
        "date",
        "value",
        "value__lag_1",
        "value__rolling_mean_2",
    ]
    assert [c.dtype for c in first.columns][-2:] == ["float64", "float64"]
    assert first.handle["value__lag_1"].iloc[2:].tolist() == [1.0, 100.0, 2.0, 200.0]
    assert first.handle["value__rolling_mean_2"].iloc[:4].isna().all()
    assert first.handle["value__rolling_mean_2"].iloc[4:].tolist() == [1.5, 150.0]
    changed = dataset.handle.copy(deep=True)
    changed.loc[changed["date"] >= pd.Timestamp("2024-01-03", tz="UTC"), "value"] = 999999.0
    second = PandasEngine().transform(dataset.with_handle(changed), [step], context)
    pd.testing.assert_frame_equal(first.handle.iloc[:4], second.handle.iloc[:4])
    pd.testing.assert_series_equal(
        first.handle["value__rolling_mean_2"], second.handle["value__rolling_mean_2"]
    )
    pd.testing.assert_frame_equal(dataset.handle, original)


@pytest.mark.parametrize("policy,expected", [("null", 6), ("drop", 2)])
def test_missing_history_and_cutoff_are_explicit(policy, expected):
    dataset, step, context = inputs(policy)
    result = PandasEngine().transform(dataset, [step], context)
    assert result.row_count == expected
    dataset, step, context = inputs("null", cutoff="2024-01-02T00:00:00Z")
    result = PandasEngine().transform(dataset, [step], context)
    assert result.row_count == 4 and result.handle["date"].max() == pd.Timestamp(
        "2024-01-02", tz="UTC"
    )


@pytest.mark.parametrize(
    "invalid", ["history", "order", "duplicate", "naive_time", "target", "collision"]
)
def test_incompatible_feature_inputs_fail_without_hidden_sort_or_imputation(invalid):
    dataset, step, context = inputs("error" if invalid == "history" else "null")
    frame = dataset.handle.copy()
    if invalid == "order":
        frame = frame.iloc[::-1]
    elif invalid == "duplicate":
        frame.loc[2, "date"] = frame.loc[0, "date"]
    elif invalid == "naive_time":
        frame["date"] = frame["date"].dt.tz_localize(None)
    elif invalid == "target":
        frame.loc[0, "value"] = float("nan")
    elif invalid == "collision":
        frame["value__lag_1"] = 0.0
        dataset = dataset.model_copy(
            update={"columns": [*dataset.columns, ColumnSpec(name="value__lag_1", dtype="float64")]}
        )
    with pytest.raises(FrameworkError) as caught:
        PandasEngine().transform(dataset.with_handle(frame), [step], context)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize(
    "changes",
    [
        {"lags": [0]},
        {"lags": [1, 1]},
        {"cutoff": "2024-01-01"},
        {"lags": [], "rolling_windows": []},
        {"target": "date"},
    ],
)
def test_feature_intent_rejects_offline(changes):
    _, step, context = inputs(**changes)
    with pytest.raises(ConfigError):
        PandasEngine().validate_step(step, context)
