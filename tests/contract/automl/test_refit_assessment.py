import math
from pathlib import Path

import pandas as pd
import pytest

from gmldf.automl.assessment import assess_forecast
from gmldf.automl.search import search_forecasts
from gmldf.automl.workers import TrainingBudget
from gmldf.core.config import MLSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity


def inputs(tmp_path, algorithm):
    fixture = Path(__file__).parents[2] / "fixtures/automl/sales.csv"
    frame = pd.read_csv(fixture)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        source_uri=fixture.as_uri(),
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    candidate = {"name": algorithm}
    if algorithm == "statsmodels.arima":
        candidate["parameters"] = {"order": [1, 1, 0], "trend": "t"}
    spec = MLSpec(
        task="forecasting",
        algorithms=[candidate],
        evaluation={"metric": "mae"},
        tuning={"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
        time_column="date",
        target="value",
        frequency="D",
        horizon=28,
        split={
            "method": "temporal_holdout",
            "train_end": "2024-11-05T00:00:00Z",
            "validation_end": "2024-12-03T00:00:00Z",
            "test_end": "2024-12-31T00:00:00Z",
        },
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        allowed_capabilities=["pandas_naive_last", "pandas_arima"],
    )
    budget = TrainingBudget(context, spec.tuning.timeout_seconds)
    selection = search_forecasts(dataset, spec, context, budget=budget)
    return dataset, spec, context, budget, selection


@pytest.mark.parametrize("algorithm", ["naive.last", "statsmodels.arima"])
def test_selected_configuration_is_refitted_once_then_assessed_on_untouched_test(
    tmp_path, algorithm
):
    dataset, spec, context, budget, selection = inputs(tmp_path, algorithm)
    original = dataset.handle.copy(deep=True)
    selected_before = selection.winner.record.model_dump()
    result = assess_forecast(dataset, spec, selection, context, budget=budget)
    assert result.selected.model_dump() == selected_before
    assert result.selected.validation_score == selection.winner.record.validation_score
    assert result.fit.row_count == 703
    assert result.fit.dataset_ids == ["raw"]
    assert result.fit.cutoff == pd.Timestamp(spec.split["validation_end"])
    assert result.fit.source_versions == {}
    assert result.fit_count == 1
    assert selection.winner.record.fit_count == 1
    assert selection.winner.fit.row_count == 675
    assert selection.winner.fit.cutoff == pd.Timestamp(spec.split["train_end"])
    assert result.model is not selection.winner.model
    assert result.model.cutoff == result.fit.cutoff
    assert result.duration_seconds >= 0
    assert result.metric == "mae"
    assert result.greater_is_better is False
    assert result.feature_signature == [ColumnSpec(name="date", dtype="timestamp", nullable=False)]
    predictions = result.predictions.handle
    assert result.predictions.id == "test_predictions"
    assert result.predictions.row_count == 28
    assert predictions["timestamp"].tolist() == original["date"].iloc[703:].tolist()
    expected = (
        math.fsum(
            abs(float(value) - prediction)
            for value, prediction in zip(
                original["value"].iloc[703:], predictions["prediction"], strict=True
            )
        )
        / 28
    )
    assert result.test_score == pytest.approx(expected)
    if algorithm == "statsmodels.arima":
        assert result.model.results.nobs == 703
        assert result.model.parameters.model_dump(mode="json") == result.selected.parameters
    else:
        assert result.model.value == original["value"].iloc[702]
    pd.testing.assert_frame_equal(dataset.handle, original)
    assert selection.winner.record.model_dump() == selected_before


@pytest.mark.parametrize("algorithm", ["naive.last", "statsmodels.arima"])
def test_test_target_mutation_changes_assessment_only(tmp_path, algorithm):
    dataset, spec, context, budget, selection = inputs(tmp_path, algorithm)
    first = assess_forecast(dataset, spec, selection, context, budget=budget)
    changed = dataset.handle.copy(deep=True)
    changed.loc[703:, "value"] += 1000.0
    second = assess_forecast(dataset.with_handle(changed), spec, selection, context, budget=budget)
    assert second.selected == first.selected
    assert second.fit == first.fit
    pd.testing.assert_frame_equal(second.predictions.handle, first.predictions.handle)
    assert second.model.model_dump_json() == first.model.model_dump_json()
    assert second.test_score != first.test_score
