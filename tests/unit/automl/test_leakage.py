from dataclasses import replace

import pandas as pd
import pytest

from gmldf.automl import assessment
from gmldf.automl.search import search_forecasts
from gmldf.automl.workers import TrainingBudget, TrainingStopped
from gmldf.core.config import AlgorithmSpec, ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity


@pytest.fixture
def selected():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, tz="UTC"),
            "value": [float(value) for value in range(10)],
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
    spec = MLSpec(
        task="forecasting",
        algorithms=[{"name": "naive.last"}],
        evaluation={"metric": "mae"},
        tuning={"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
        target="value",
        time_column="date",
        frequency="D",
        horizon=2,
        split={
            "method": "temporal_holdout",
            "train_end": "2024-01-06T00:00:00Z",
            "validation_end": "2024-01-08T00:00:00Z",
            "test_end": "2024-01-10T00:00:00Z",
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
        artifact_root="file:///tmp/run",
        allowed_capabilities=["pandas_naive_last"],
    )
    clock = [0.0]
    budget = TrainingBudget(context, 30.0, clock=lambda: clock[0])
    selection = search_forecasts(dataset, spec, context, budget=budget)
    return dataset, spec, context, budget, selection, clock


def test_assessment_fit_provenance_and_separate_phase_accounting(selected):
    dataset, spec, context, budget, selection, _ = selected
    result = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    assert result.fit.source_versions == {"raw": "v1"}
    assert result.fit.row_count == 8
    assert result.model.value == 7.0
    assert result.test_score == 1.5
    assert result.predictions.handle["prediction"].tolist() == [7.0, 7.0]
    assert result.fit_count == selection.winner.record.fit_count == 1


@pytest.mark.parametrize("reason", ["deadline", "cancelled", "failed"])
def test_partial_search_cannot_be_assessed(selected, monkeypatch, reason):
    dataset, spec, context, budget, selection, _ = selected
    selection = replace(selection, stop_reason=reason)
    monkeypatch.setattr(assessment, "run_in_worker", lambda *a, **kw: pytest.fail("fit started"))
    with pytest.raises(ConfigError) as caught:
        assessment.assess_forecast(
            dataset.with_handle(None), spec, selection, context, budget=budget
        )
    assert caught.value.path == "ml.selection"


@pytest.mark.parametrize("change", ["source_version", "split", "domain", "seed", "winner"])
def test_stale_selection_is_rejected_before_assessment_fit(selected, monkeypatch, change):
    dataset, spec, context, budget, selection, _ = selected
    if change == "source_version":
        dataset = dataset.model_copy(update={"source_version": "v2"})
    elif change == "split":
        dataset = dataset.with_handle(
            dataset.handle.assign(date=dataset.handle.date + pd.Timedelta(days=1))
        )
        spec.split = {
            key: (pd.Timestamp(value) + pd.Timedelta(days=1)).isoformat()
            if key != "method"
            else value
            for key, value in spec.split.items()
        }
    elif change == "domain":
        spec.algorithms = [AlgorithmSpec(name="statsmodels.arima")]
        spec = MLSpec.model_validate(spec.model_dump())
    elif change == "seed":
        spec.tuning.seed = 43
    else:
        altered = selection.winner.record.model_copy(update={"validation_score": 0.0})
        selection = replace(selection, winner=replace(selection.winner, record=altered))
    monkeypatch.setattr(assessment, "run_in_worker", lambda *a, **kw: pytest.fail("fit started"))
    with pytest.raises(ConfigError) as caught:
        assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    assert caught.value.path == "ml.selection"


@pytest.mark.parametrize("change", ["expired", "context", "allowance"])
def test_assessment_cannot_reset_or_replace_shared_budget(selected, monkeypatch, change):
    dataset, spec, context, budget, selection, clock = selected
    if change == "expired":
        clock[0] = 30.0
    elif change == "context":
        context = context.model_copy(update={"cancelled": lambda: True})
    else:
        spec.tuning.timeout_seconds = 1.0
    monkeypatch.setattr(assessment, "run_in_worker", lambda *a, **kw: pytest.fail("fit started"))
    error = TrainingStopped if change == "expired" else ConfigError
    with pytest.raises(error):
        assessment.assess_forecast(
            dataset.with_handle(None), spec, selection, context, budget=budget
        )


def test_inexact_integer_test_targets_reject_without_reporting_false_zero_mae(selected):
    dataset, spec, context, budget, selection, _ = selected
    frame = dataset.handle.copy(deep=True)
    frame["value"] = frame["value"].astype("int64")
    frame.loc[8:, "value"] = 2**53 + 1
    with pytest.raises(FrameworkError) as caught:
        assessment.assess_forecast(
            dataset.with_handle(frame), spec, selection, context, budget=budget
        )
    assert caught.value.error.code == "DATA_INVALID"
    assert caught.value.error.path == "ml.target"


def test_selection_cannot_exceed_current_configured_trial_cap(selected, monkeypatch):
    dataset, spec, context, budget, _, _ = selected
    spec.algorithms.append(AlgorithmSpec(name="statsmodels.arima", parameters={"order": [0, 0, 0]}))
    spec.tuning.max_trials = 2
    context = context.model_copy(
        update={"allowed_capabilities": ["pandas_naive_last", "pandas_arima"]}
    )
    budget = TrainingBudget(context, spec.tuning.timeout_seconds)
    selection = search_forecasts(dataset, spec, context, budget=budget)
    assert len(selection.candidates) == 2
    spec.tuning.max_trials = 1
    monkeypatch.setattr(assessment, "run_in_worker", lambda *a, **kw: pytest.fail("fit started"))
    with pytest.raises(ConfigError) as caught:
        assessment.assess_forecast(
            dataset.with_handle(None), spec, selection, context, budget=budget
        )
    assert caught.value.path == "ml.selection"


@pytest.mark.parametrize("reason", ["deadline", "cancelled"])
def test_shared_budget_stops_and_reaps_actual_running_assessment(
    selected, tmp_path, monkeypatch, reason
):
    import os

    dataset, spec, context, _, _, clock = selected
    marker = tmp_path / "assessment.pid"

    def cancelled():
        if marker.exists():
            if reason == "deadline":
                clock[0] = 30.0
                return False
            return True
        return False

    context = context.model_copy(update={"cancelled": cancelled})
    budget = TrainingBudget(context, spec.tuning.timeout_seconds, clock=lambda: clock[0])
    selection = search_forecasts(dataset, spec, context, budget=budget)
    clock[0] = 20.0
    code = f"""
import os, time
from pathlib import Path
marker = Path({str(marker)!r})
ready = marker.with_suffix('.pending')
ready.write_text(str(os.getpid()))
ready.replace(marker)
time.sleep(30)
"""
    original = assessment.run_in_worker

    def blocked(function, *args, budget, **kwargs):
        assert budget.remaining() == 10.0
        return original(exec, code, budget=budget)

    monkeypatch.setattr(assessment, "run_in_worker", blocked)
    with pytest.raises(TrainingStopped) as caught:
        assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    assert caught.value.reason == reason
    assert caught.value.worker_pid == int(marker.read_text())
    assert caught.value.worker_exitcode < 0
    with pytest.raises(ProcessLookupError):
        os.kill(caught.value.worker_pid, 0)
    assert selection.winner.record.fit_count == 1


def test_missing_artifact_provider_rejects_before_serialization(selected, monkeypatch):
    dataset, spec, context, budget, selection, _ = selected
    assessed = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    monkeypatch.setattr(
        assessment, "run_in_worker", lambda *a, **kw: pytest.fail("serialization started")
    )
    with pytest.raises(FrameworkError) as caught:
        assessment.publish_assessment(assessed, selection, context, budget=budget)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "model.artifact_saver"


def test_publication_cannot_substitute_budget_context(selected, monkeypatch):
    dataset, spec, context, budget, selection, _ = selected
    assessed = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    other = context.model_copy(update={"artifact_saver": lambda *a: None})
    monkeypatch.setattr(
        assessment, "run_in_worker", lambda *a, **kw: pytest.fail("serialization started")
    )
    with pytest.raises(ConfigError) as caught:
        assessment.publish_assessment(assessed, selection, other, budget=budget)
    assert caught.value.path == "ml.tuning"


@pytest.mark.parametrize("reason", ["deadline", "cancelled", "callback_error"])
def test_stop_after_publication_retains_completed_evaluated_artifact(selected, tmp_path, reason):
    from pathlib import Path
    from urllib.parse import unquote, urlsplit

    from gmldf.automl.workers import TrainingFailed
    from gmldf.model_lifecycle.local import save

    dataset, spec, context, _, _, clock = selected
    finished = [False]

    def cancelled():
        if finished[0] and reason == "callback_error":
            raise RuntimeError("PRIVATE-CALLBACK")
        return finished[0] and reason == "cancelled"

    def saver(result, context):
        reference = save(result, context)
        finished[0] = True
        if reason == "deadline":
            clock[0] = 30.0
        return reference

    context = context.model_copy(
        update={
            "artifact_saver": saver,
            "cancelled": cancelled,
            "artifact_root": tmp_path.as_uri(),
            "allowed_capabilities": ["pandas_naive_last", "local_model_bundle_save"],
        }
    )
    budget = TrainingBudget(context, 30.0, clock=lambda: clock[0])
    selection = search_forecasts(dataset, spec, context, budget=budget)
    assessed = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    error_type = TrainingFailed if reason == "callback_error" else TrainingStopped
    with pytest.raises(error_type) as caught:
        assessment.publish_assessment(assessed, selection, context, budget=budget)
    if reason == "callback_error":
        assert caught.value.error.code == "EXECUTION_FAILED"
        assert "PRIVATE-CALLBACK" not in str(caught.value)
    else:
        assert caught.value.reason == reason
    result = caught.value.evaluated_result
    assert result.assessment.model == result.evaluated_model == result.model
    assert result.evaluated_fit.row_count == 8
    assert result.pipeline.content is not None
    assert Path(unquote(urlsplit(result.model.uri).path)).is_file()
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("failure", ["exception", "wrong_reference"])
def test_artifact_saver_failure_is_visible_and_safe(selected, failure):
    dataset, spec, context, _, _, _ = selected

    def saver(result, context):
        if failure == "exception":
            raise RuntimeError("PRIVATE-SENTINEL")
        return result.model.model_copy(update={"kind": "report"})

    context = context.model_copy(update={"artifact_saver": saver})
    budget = TrainingBudget(context, 30.0)
    selection = search_forecasts(dataset, spec, context, budget=budget)
    assessed = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    with pytest.raises(FrameworkError) as caught:
        assessment.publish_assessment(assessed, selection, context, budget=budget)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert "PRIVATE-SENTINEL" not in str(caught.value)


def test_changed_candidate_ranking_cannot_publish_old_selection(selected):
    dataset, spec, context, _, _, _ = selected
    spec.algorithms.append(AlgorithmSpec(name="statsmodels.arima", parameters={"order": [0, 0, 0]}))
    spec.tuning.max_trials = 2
    context = context.model_copy(
        update={
            "artifact_saver": lambda *args: pytest.fail("invalid ranking was published"),
            "allowed_capabilities": ["pandas_naive_last", "pandas_arima"],
        }
    )
    budget = TrainingBudget(context, 30.0)
    selection = search_forecasts(dataset, spec, context, budget=budget)
    assert len(selection.candidates) == 2
    assert all(record.status == "succeeded" for record in selection.candidates)
    assert selection.winner.record == selection.candidates[0]
    assessed = assessment.assess_forecast(dataset, spec, selection, context, budget=budget)
    changed = selection.candidates[1].model_copy(update={"validation_score": 0.0})
    selection = replace(selection, candidates=(selection.candidates[0], changed))
    with pytest.raises(FrameworkError) as caught:
        assessment.publish_assessment(assessed, selection, context, budget=budget)
    assert caught.value.error.code == "DATA_INVALID"
    assert caught.value.error.path == "ml.assessment"
