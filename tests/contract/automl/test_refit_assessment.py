import math
from pathlib import Path

import pandas as pd
import pytest

from gmldf.automl.assessment import assess_forecast, publish_assessment
from gmldf.automl.search import search_forecasts
from gmldf.automl.workers import TrainingBudget
from gmldf.core.config import MLSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity, TrainingResult
from gmldf.model_lifecycle.local import save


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
        allowed_capabilities=["pandas_naive_last", "pandas_arima", "local_model_bundle_save"],
        artifact_saver=lambda result, context: save(result, context),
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


@pytest.mark.parametrize("algorithm", ["naive.last", "statsmodels.arima"])
def test_published_training_result_identifies_exact_assessed_pipeline(tmp_path, algorithm):
    import json
    import pickle
    from urllib.parse import unquote, urlsplit
    from zipfile import ZipFile

    from gmldf.automl.candidates.naive import NaiveModel

    dataset, spec, context, budget, selection = inputs(tmp_path, algorithm)
    assessed = assess_forecast(dataset, spec, selection, context, budget=budget)
    result = publish_assessment(assessed, selection, context, budget=budget)
    assert isinstance(result, TrainingResult)
    assert result.model == result.evaluated_model == result.assessment.model
    assert result.model.uri.startswith(tmp_path.as_uri())
    assert result.refit_model is None
    assert result.assessment.validation_score == selection.winner.record.validation_score
    assert result.assessment.test_score == assessed.test_score
    assert result.assessment_fit_count == 1
    assert result.assessment_duration_seconds >= 0
    assert result.candidates == list(selection.candidates)
    assert result.resolved_search == list(selection.resolved_search)
    assert result.evaluated_fit == assessed.fit
    assert result.feature_signature == assessed.feature_signature
    pd.testing.assert_frame_equal(result.predictions.handle, assessed.predictions.handle)
    path = Path(unquote(urlsplit(result.model.uri).path))
    with ZipFile(path) as bundle:
        content = bundle.read("pipeline.bin")
        manifest = json.loads(bundle.read("manifest.json"))
    assert result.pipeline.content == content
    assert result.pipeline.task == "forecasting"
    assert result.pipeline.selected_trial_id == selection.winner.record.trial_id
    assert result.pipeline.preprocessing == []
    assert manifest["training_result"]["pipeline"] == result.pipeline.model_dump(mode="json")
    if algorithm == "naive.last":
        assert result.pipeline.format == "gmldf.naive.last.json.v1"
        restored = NaiveModel.model_validate_json(content)
    else:
        assert result.pipeline.format == "gmldf.statsmodels.arima.pickle.v1"
        restored = pickle.loads(content)
        assert restored.results.nobs == 703
    assert restored.cutoff == result.evaluated_fit.cutoff
    pd.testing.assert_frame_equal(restored.forecast(28), result.predictions.handle)
    metadata_only = TrainingResult.model_validate_json(result.model_dump_json())
    assert metadata_only.model == result.model
    assert metadata_only.pipeline.content is None
    assert metadata_only.predictions.handle is None


@pytest.mark.parametrize("change", ["model", "predictions", "joint", "score", "fit"])
def test_assessed_model_and_predictions_cannot_drift_before_publication(tmp_path, change):
    from dataclasses import replace

    from gmldf.core.errors import FrameworkError

    dataset, spec, context, budget, selection = inputs(tmp_path, "naive.last")
    assessed = assess_forecast(dataset, spec, selection, context, budget=budget)
    if change in {"model", "joint"}:
        assessed = replace(
            assessed, model=assessed.model.model_copy(update={"value": assessed.model.value + 10.0})
        )
    if change in {"predictions", "joint"}:
        assessed.predictions.handle["prediction"] += 10.0
    elif change == "score":
        assessed = replace(assessed, test_score=assessed.test_score + 10.0)
    elif change == "fit":
        assessed = replace(assessed, fit=assessed.fit.model_copy(update={"row_count": 704}))
    with pytest.raises(FrameworkError) as caught:
        publish_assessment(assessed, selection, context, budget=budget)
    assert caught.value.error.code == "DATA_INVALID"
    assert caught.value.error.path == "ml.assessment"
    assert list(tmp_path.iterdir()) == []
