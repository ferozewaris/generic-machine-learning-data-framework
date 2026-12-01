import math
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd
import pytest

from gmldf.automl.assessment import assess_forecast, publish_assessment
from gmldf.automl.search import search_forecasts
from gmldf.automl.workers import TrainingBudget, TrainingStopped
from gmldf.core.config import MLSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.model_lifecycle.local import load, save


@pytest.fixture
def evaluated(tmp_path, request):
    algorithm = getattr(request, "param", "naive.last")
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=40, tz="UTC"),
            "value": [10.0 + i * 0.2 + math.sin(i) for i in range(40)],
        }
    )
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        source_version="v1",
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    candidate = {"name": algorithm}
    if algorithm == "statsmodels.arima":
        candidate["parameters"] = {"order": [1, 0, 0], "trend": "c"}
    spec = MLSpec(
        task="forecasting",
        algorithms=[candidate],
        evaluation={"metric": "mae"},
        tuning={"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
        time_column="date",
        target="value",
        frequency="D",
        horizon=8,
        split={
            "method": "temporal_holdout",
            "train_end": "2024-01-24T00:00:00Z",
            "validation_end": "2024-02-01T00:00:00Z",
            "test_end": "2024-02-09T00:00:00Z",
        },
    )
    state = {"clock": 0.0, "stop": None, "saved": 0}
    marker = tmp_path / "worker-ready"

    def clock():
        expired = state["stop"] == "deadline" and marker.exists()
        late = state["saved"] >= 2 and state.get("late_stop") == "deadline"
        return 31.0 if expired or late else state["clock"]

    def cancelled():
        if state["saved"] >= 2 and state.get("late_stop") == "callback_error":
            raise RuntimeError("PRIVATE-MONITOR-ERROR")
        return (state["stop"] == "cancelled" and marker.exists()) or (
            state["saved"] >= 2 and state.get("late_stop") == "cancelled"
        )

    def saver(result, context):
        if result.refit_model is not None and state.get("fail_save"):
            raise RuntimeError("PRIVATE-SAVER-ERROR")
        reference = save(result, context)
        state["saved"] += 1
        return reference

    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        trusted_artifact_roots=[tmp_path.as_uri()],
        allowed_capabilities=[
            "pandas_naive_last",
            "pandas_arima",
            "local_model_bundle_save",
            "local_model_bundle_load",
            "local_forecast_predict",
            "local_pickle_load",
        ],
        artifact_saver=saver,
        cancelled=cancelled,
    )
    budget = TrainingBudget(context, 30.0, clock=clock)
    selection = search_forecasts(dataset, spec, context, budget=budget)
    assessment = assess_forecast(dataset, spec, selection, context, budget=budget)
    result = publish_assessment(assessment, selection, context, budget=budget)
    return dataset, spec, context, budget, result, state, marker


def artifact_bytes(reference):
    return Path(unquote(urlsplit(reference.uri).path)).read_bytes()


def test_default_refit_flag_returns_exact_evaluated_result_without_access_or_fit(
    evaluated, monkeypatch
):
    from gmldf.automl import refit

    dataset, spec, context, budget, result, state, _ = evaluated
    monkeypatch.setattr(refit, "run_in_worker", lambda *a, **kw: pytest.fail("unexpected refit"))
    assert spec.refit_on_all_data is False
    assert (
        refit.refit_forecast(dataset.with_handle(None), spec, result, context, budget=budget)
        is result
    )
    assert state["saved"] == 1
    assert result.refit_model is None


@pytest.mark.parametrize("evaluated", ["naive.last", "statsmodels.arima"], indirect=True)
def test_requested_refit_uses_all_supplied_data_and_preserves_evaluated_evidence(
    evaluated, monkeypatch
):
    from gmldf.automl import refit, search

    dataset, spec, context, budget, result, state, _ = evaluated
    original = artifact_bytes(result.evaluated_model)
    assessment = result.assessment.model_dump()
    candidates = [item.model_dump() for item in result.candidates]
    predictions = result.predictions.handle.copy(deep=True)
    monkeypatch.setattr(
        search, "search_forecasts", lambda *a, **kw: pytest.fail("refit triggered another search")
    )
    spec = spec.model_copy(update={"refit_on_all_data": True})
    refitted = refit.refit_forecast(dataset, spec, result, context, budget=budget)
    assert refitted.model == refitted.refit_model != refitted.evaluated_model
    assert refitted.evaluated_model == result.evaluated_model
    assert refitted.assessment.model_dump() == assessment
    assert [item.model_dump() for item in refitted.candidates] == candidates
    assert refitted.evaluated_fit == result.evaluated_fit
    assert refitted.refit_fit.row_count == 40
    assert refitted.refit_fit.cutoff == dataset.handle["date"].iloc[-1]
    assert refitted.refit_fit.dataset_ids == ["raw"]
    assert refitted.refit_fit.source_versions == {"raw": "v1"}
    assert refitted.refit_fit_count == 1
    assert refitted.refit_duration_seconds >= 0.0
    assert refitted.assessment_fit_count == result.assessment_fit_count == 1
    assert state["saved"] == 2
    assert artifact_bytes(result.evaluated_model) == original
    pd.testing.assert_frame_equal(refitted.predictions.handle, predictions)
    predictor = load(refitted.model, context)
    assert predictor.fit == refitted.refit_fit
    assert predictor.model == refitted.refit_model
    future = pd.DataFrame({"date": pd.date_range("2024-02-10", periods=3, tz="UTC")})
    data = DatasetRef(
        id="future", engine="pandas", materialization="memory", columns=refitted.feature_signature
    ).with_handle(future)
    output = predictor.predict(data)
    assert output.model == refitted.refit_model
    assert output.predictions.handle["timestamp"].iloc[0] > result.evaluated_fit.cutoff
    assert result.model == result.evaluated_model
    assert result.refit_model is None


@pytest.mark.parametrize("reason", ["deadline", "cancelled"])
def test_refit_reuses_consumed_budget_and_stops_owned_worker(evaluated, monkeypatch, reason):
    from gmldf.automl import refit

    dataset, spec, context, budget, result, state, marker = evaluated
    original = artifact_bytes(result.evaluated_model)
    state["clock"] = 20.0
    state["stop"] = reason
    run_worker = refit.run_in_worker
    code = f"""
import os,time
from pathlib import Path
marker = Path({str(marker)!r})
pending = marker.with_suffix('.pending')
pending.write_text(str(os.getpid()))
pending.replace(marker)
time.sleep(30)
"""

    def blocked(function, *args, budget, **kwargs):
        assert budget.remaining() == 10.0
        return run_worker(exec, code, budget=budget)

    monkeypatch.setattr(refit, "run_in_worker", blocked)
    with pytest.raises(TrainingStopped) as caught:
        refit.refit_forecast(
            dataset,
            spec.model_copy(update={"refit_on_all_data": True}),
            result,
            context,
            budget=budget,
        )
    assert caught.value.reason == reason
    assert caught.value.evaluated_result.model == result.evaluated_model
    assert caught.value.worker_pid == int(marker.read_text())
    assert caught.value.worker_exitcode < 0
    with pytest.raises(ProcessLookupError):
        os.kill(caught.value.worker_pid, 0)
    assert state["saved"] == 1
    assert artifact_bytes(result.evaluated_model) == original


@pytest.mark.parametrize("change", ["task", "preprocessing", "metric", "direction"])
def test_refit_rejects_incompatible_evaluated_pipeline_before_new_fit(
    evaluated, change, monkeypatch
):
    from gmldf.automl import refit
    from gmldf.core.config import ConfigError
    from gmldf.core.errors import FrameworkError

    dataset, spec, context, budget, result, _, _ = evaluated
    if change in {"task", "preprocessing"}:
        update = (
            {"task": "regression"}
            if change == "task"
            else {"preprocessing": ["unavailable-transform"]}
        )
        result = result.model_copy(update={"pipeline": result.pipeline.model_copy(update=update)})
    else:
        update = {"metric": "accuracy"} if change == "metric" else {"greater_is_better": True}
        result = result.model_copy(
            update={"assessment": result.assessment.model_copy(update=update)}
        )
    monkeypatch.setattr(
        refit, "run_in_worker", lambda *a, **kw: pytest.fail("incompatible result reached fitting")
    )
    with pytest.raises((ConfigError, FrameworkError)):
        refit.refit_forecast(
            dataset,
            spec.model_copy(update={"refit_on_all_data": True}),
            result,
            context,
            budget=budget,
        )


@pytest.mark.parametrize("reason", ["deadline", "cancelled", "callback_error"])
def test_late_refit_stop_retains_both_completed_artifacts(evaluated, reason):
    from gmldf.automl.refit import refit_forecast
    from gmldf.automl.workers import TrainingFailed

    dataset, spec, context, budget, result, state, _ = evaluated
    original = artifact_bytes(result.model)
    state["late_stop"] = reason
    error = TrainingFailed if reason == "callback_error" else TrainingStopped
    with pytest.raises(error) as caught:
        refit_forecast(
            dataset,
            spec.model_copy(update={"refit_on_all_data": True}),
            result,
            context,
            budget=budget,
        )
    completed = caught.value.evaluated_result
    assert completed.evaluated_model == result.evaluated_model
    assert completed.model == completed.refit_model != result.model
    assert completed.assessment == result.assessment
    assert completed.refit_fit.row_count == 40
    assert artifact_bytes(completed.model)
    assert artifact_bytes(result.model) == original
    assert state["saved"] == 2
    assert "PRIVATE" not in str(caught.value)
    if reason == "callback_error":
        assert caught.value.error.code == "EXECUTION_FAILED"
    else:
        assert caught.value.reason == reason


def test_refit_publication_failure_is_visible_and_preserves_evaluated_artifact(evaluated):
    from gmldf.automl.refit import refit_forecast
    from gmldf.automl.workers import TrainingFailed

    dataset, spec, context, budget, result, state, _ = evaluated
    original = artifact_bytes(result.model)
    state["fail_save"] = True
    with pytest.raises(TrainingFailed) as caught:
        refit_forecast(
            dataset,
            spec.model_copy(update={"refit_on_all_data": True}),
            result,
            context,
            budget=budget,
        )
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert caught.value.evaluated_result is result
    assert caught.value.evaluated_result.refit_model is None
    assert state["saved"] == 1
    assert artifact_bytes(result.model) == original
    assert "PRIVATE" not in str(caught.value)


@pytest.mark.parametrize("change", ["context", "allowance"])
def test_refit_cannot_replace_the_authoritative_budget_binding(evaluated, change, monkeypatch):
    from gmldf.automl import refit
    from gmldf.core.config import ConfigError

    dataset, spec, context, budget, result, _, _ = evaluated
    if change == "context":
        context = context.model_copy()
    else:
        spec = spec.model_copy(
            update={"tuning": spec.tuning.model_copy(update={"timeout_seconds": 29.0})}
        )
    monkeypatch.setattr(refit, "run_in_worker", lambda *a, **kw: pytest.fail("new fit"))
    with pytest.raises(ConfigError):
        refit.refit_forecast(
            dataset.with_handle(None),
            spec.model_copy(update={"refit_on_all_data": True}),
            result,
            context,
            budget=budget,
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_expired_run_cannot_claim_refit_phase_success(evaluated, enabled, monkeypatch):
    from gmldf.automl import refit

    dataset, spec, context, budget, result, state, _ = evaluated
    state["clock"] = 30.0
    monkeypatch.setattr(refit, "run_in_worker", lambda *a, **kw: pytest.fail("fit after expiry"))
    with pytest.raises(TrainingStopped) as caught:
        refit.refit_forecast(
            dataset.with_handle(None),
            spec.model_copy(update={"refit_on_all_data": enabled}),
            result,
            context,
            budget=budget,
        )
    assert caught.value.reason == "deadline"
    assert caught.value.evaluated_result is result
    assert state["saved"] == 1
