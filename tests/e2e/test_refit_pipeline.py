"""Real local provider composition; CLI training orchestration belongs to T020."""

import hashlib

import pandas as pd
import pytest
import yaml

from gmldf.automl.assessment import assess_forecast, publish_assessment
from gmldf.automl.refit import refit_forecast
from gmldf.automl.search import search_forecasts
from gmldf.automl.workers import TrainingBudget
from gmldf.core.config import load_config
from gmldf.core.types import DatasetRef, RunContext, RunIdentity
from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter
from gmldf.model_lifecycle.local import load, save


@pytest.mark.parametrize("enabled", [False, True])
def test_csv_config_to_assessment_optional_refit_and_loaded_future_predictions(tmp_path, enabled):
    source = tmp_path / "input.csv"
    dates = pd.date_range("2024-01-01", periods=40)
    source.write_text(
        "date,value\n" + "".join(f"{date:%Y-%m-%d},{i}.0\n" for i, date in enumerate(dates))
    )
    config_data = {
        "schema_version": 1,
        "name": "refit-provider-check",
        "kind": "train",
        "engine": "pandas",
        "execution": {"profile": "local"},
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": source.as_uri(),
                "columns": {"date": "timestamp", "value": "float64"},
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_values": ["NULL"],
                    "date_formats": {"date": "%Y-%m-%d"},
                    "utc": True,
                },
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "test_predictions",
                "dataset": "ml.test_predictions",
                "connector": "csv",
                "location": (tmp_path / "test-predictions.csv").as_uri(),
                "options": {
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "null_value": "NULL",
                    "date_formats": {"timestamp": "%Y-%m-%dT%H:%M:%S%z"},
                },
            }
        ],
        "ml": {
            "task": "forecasting",
            "algorithms": [{"name": "naive.last"}],
            "evaluation": {"metric": "mae"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
            "time_column": "date",
            "target": "value",
            "frequency": "D",
            "horizon": 8,
            "refit_on_all_data": enabled,
            "split": {
                "method": "temporal_holdout",
                "train_end": "2024-01-24T00:00:00Z",
                "validation_end": "2024-02-01T00:00:00Z",
                "test_end": "2024-02-09T00:00:00Z",
            },
        },
    }
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config_data))
    config = load_config(path)
    root = (tmp_path / "artifacts").as_uri()
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + hashlib.sha256(config.model_dump_json().encode()).hexdigest(),
            code_version="provider-test",
            environment={"python": "3.11"},
        ),
        artifact_root=root,
        trusted_artifact_roots=[root],
        allowed_capabilities=[
            "pandas_csv_read",
            "pandas_csv_write_new",
            "pandas_naive_last",
            "local_model_bundle_save",
            "local_model_bundle_load",
            "local_forecast_predict",
        ],
        artifact_saver=save,
    )
    budget = TrainingBudget(context, config.ml.tuning.timeout_seconds)
    dataset = PandasCSVReader().read(config.sources[0], context)
    selection = search_forecasts(dataset, config.ml, context, budget=budget)
    assessment = assess_forecast(dataset, config.ml, selection, context, budget=budget)
    evaluated = publish_assessment(assessment, selection, context, budget=budget)
    result = refit_forecast(dataset, config.ml, evaluated, context, budget=budget)
    receipt = PandasCSVWriter().write(result.predictions, config.outputs[0], context)
    assert receipt.row_count == 8
    assert pd.read_csv(tmp_path / "test-predictions.csv")["prediction"].to_list() == [31.0] * 8
    assert result.assessment.model == evaluated.evaluated_model
    assert result.assessment.test_score == pytest.approx(4.5)
    assert len(list((tmp_path / "artifacts").glob("*.gmldf.zip"))) == (2 if enabled else 1)
    predictor = load(result.model, context)
    cutoff = (
        pd.Timestamp("2024-02-09", tz="UTC") if enabled else pd.Timestamp("2024-02-01", tz="UTC")
    )
    future = pd.DataFrame(
        {"date": pd.date_range(cutoff + pd.Timedelta(days=1), periods=3, freq="D")}
    )
    data = DatasetRef(
        id="future",
        engine="pandas",
        materialization="memory",
        columns=list(predictor.feature_signature),
    ).with_handle(future)
    prediction = predictor.predict(data)
    assert prediction.model == result.model
    assert prediction.predictions.handle["prediction"].to_list() == [39.0 if enabled else 31.0] * 3
    assert predictor.fit.cutoff == cutoff
    assert predictor.fit.row_count == (40 if enabled else 32)
