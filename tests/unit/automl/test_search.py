import math
from pathlib import Path

import pandas as pd
import pytest

from gmldf.automl import search
from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity


def inputs(algorithms, *, max_trials=8):
    frame = pd.read_csv(Path(__file__).parents[2] / "fixtures/automl/sales.csv")
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    spec = MLSpec(
        task="forecasting",
        algorithms=algorithms,
        evaluation={"metric": "mae"},
        tuning={"max_trials": max_trials, "timeout_seconds": 30.0, "seed": 42},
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
        artifact_root="file:///tmp/run",
        allowed_capabilities=["pandas_arima", "pandas_naive_last"],
    )
    return dataset, spec, context


def test_explicit_baseline_can_win_and_records_versioned_candidate_accounting():
    dataset, spec, context = inputs(
        [{"name": "statsmodels.arima", "parameters": {"order": [0, 0, 0]}}, {"name": "naive.last"}]
    )
    dataset.handle["value"] = 100.0
    result = search.search_forecasts(dataset, spec, context)
    assert result.stop_reason == "exhausted"
    assert [trial.algorithm for trial in result.candidates] == ["statsmodels.arima", "naive.last"]
    assert [trial.trial_id for trial in result.candidates] == ["trial_0", "trial_1"]
    assert result.winner.record.algorithm == "naive.last"
    assert result.winner.record.validation_score == 0.0
    assert result.winner.fit.row_count == 675
    for trial, domain in zip(result.candidates, result.resolved_search, strict=True):
        assert trial.status == "succeeded"
        assert trial.defaults_version == domain.defaults_version
        assert trial.fit_count == 1
        assert trial.seed == 42
        assert trial.duration_seconds >= 0
        assert math.isfinite(trial.validation_score)


def test_global_trial_cap_counts_each_configuration_once_in_configured_order():
    dataset, spec, context = inputs(
        [
            {
                "name": "statsmodels.arima",
                "search_space": {"order": [[0, 0, 0], [1, 0, 0], [1, 1, 0]]},
            },
            {"name": "naive.last"},
        ],
        max_trials=2,
    )
    result = search.search_forecasts(dataset, spec, context)
    assert result.stop_reason == "trial_limit"
    assert len(result.candidates) == 2
    assert [trial.parameters["order"] for trial in result.candidates] == [[0, 0, 0], [1, 0, 0]]
    assert all(trial.algorithm == "statsmodels.arima" for trial in result.candidates)
    assert [domain.algorithm for domain in result.resolved_search] == [
        "statsmodels.arima",
        "naive.last",
    ]


def test_unlisted_baseline_never_fits_even_when_installed(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unlisted baseline was fitted")

    monkeypatch.setattr(search, "evaluate_naive", unexpected)
    dataset, spec, context = inputs(
        [{"name": "statsmodels.arima", "parameters": {"order": [1, 1, 0]}}]
    )
    result = search.search_forecasts(dataset, spec, context)
    assert len(result.candidates) == 1
    assert result.winner.record.algorithm == "statsmodels.arima"


def test_candidate_nonconvergence_stays_visible_and_does_not_block_successful_candidate():
    dataset, spec, context = inputs(
        [
            {
                "name": "statsmodels.arima",
                "parameters": {"order": [2, 1, 2], "trend": "t", "maxiter": 1},
            },
            {"name": "naive.last"},
        ]
    )
    result = search.search_forecasts(dataset, spec, context)
    assert [trial.status for trial in result.candidates] == ["failed", "succeeded"]
    assert result.candidates[0].error.code == "EXECUTION_FAILED"
    assert result.candidates[0].validation_score is None
    assert result.winner.record.algorithm == "naive.last"
    assert result.winner.record.trial_id == "trial_1"


def test_all_failed_trials_preserve_evidence_without_inventing_a_winner():
    dataset, spec, context = inputs(
        [
            {
                "name": "statsmodels.arima",
                "parameters": {"order": [2, 1, 2], "trend": "t", "maxiter": 1},
            }
        ]
    )
    result = search.search_forecasts(dataset, spec, context)
    assert result.winner is None
    assert len(result.candidates) == 1
    assert result.candidates[0].status == "failed"


def test_test_target_changes_cannot_alter_validation_selection():
    dataset, spec, context = inputs(
        [
            {"name": "statsmodels.arima", "parameters": {"order": [1, 1, 0], "trend": "t"}},
            {"name": "naive.last"},
        ]
    )
    first = search.search_forecasts(dataset, spec, context)
    changed = dataset.handle.copy(deep=True)
    changed.loc[703:, "value"] += 1000000.0
    second = search.search_forecasts(dataset.with_handle(changed), spec, context)
    assert second.winner.record.algorithm == first.winner.record.algorithm
    assert [trial.validation_score for trial in second.candidates] == [
        trial.validation_score for trial in first.candidates
    ]
    pd.testing.assert_frame_equal(first.winner.predictions.handle, second.winner.predictions.handle)


@pytest.mark.parametrize("change", ["unknown", "policy", "engine", "data", "parameters"])
def test_full_preflight_and_shared_data_errors_reject_before_any_fit(change, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("fit started before full validation")

    monkeypatch.setattr(search, "evaluate_naive", unexpected)
    monkeypatch.setattr(search, "evaluate_arima", unexpected)
    dataset, spec, context = inputs([{"name": "naive.last"}, {"name": "statsmodels.arima"}])
    if change == "unknown":
        spec.algorithms[1].name = "unknown.installed"
    elif change == "policy":
        context = context.model_copy(update={"allowed_capabilities": ["pandas_naive_last"]})
    elif change == "engine":
        dataset = dataset.model_copy(update={"engine": "spark"})
    elif change == "data":
        dataset.handle.loc[0, "value"] = float("nan")
    else:
        spec.algorithms[1].parameters = {"order": [1, 3, 0]}
    with pytest.raises((ConfigError, FrameworkError)):
        search.search_forecasts(dataset, spec, context)


def test_failed_trial_consumes_the_cap_without_retry_or_implicit_fallback():
    dataset, spec, context = inputs(
        [
            {
                "name": "statsmodels.arima",
                "parameters": {"order": [2, 1, 2], "trend": "t", "maxiter": 1},
            },
            {"name": "naive.last"},
        ],
        max_trials=1,
    )
    result = search.search_forecasts(dataset, spec, context)
    assert result.stop_reason == "trial_limit"
    assert result.winner is None
    assert len(result.candidates) == 1
    assert result.candidates[0].status == "failed"
    assert result.candidates[0].fit_count == 1
    assert result.candidates[0].defaults_version == "statsmodels.arima.v1"


def test_failed_trials_retain_known_split_and_source_version_provenance():
    dataset, spec, context = inputs(
        [
            {
                "name": "statsmodels.arima",
                "parameters": {"order": [2, 1, 2], "trend": "t", "maxiter": 1},
            },
            {"name": "naive.last"},
        ]
    )
    result = search.search_forecasts(dataset, spec, context)
    assert result.candidates[0].split_id is not None
    assert result.candidates[0].split_id == result.candidates[1].split_id
    versioned = search.search_forecasts(
        dataset.model_copy(update={"source_version": "v2"}), spec, context
    )
    assert versioned.candidates[0].split_id != result.candidates[0].split_id
    assert versioned.candidates[0].split_id == versioned.candidates[1].split_id


@pytest.mark.parametrize("reverse", [False, True])
def test_actual_equal_mae_ties_follow_configured_algorithm_order(reverse):
    algorithms = [
        {"name": "statsmodels.arima", "parameters": {"order": [0, 0, 0]}},
        {"name": "naive.last"},
    ]
    if reverse:
        algorithms.reverse()
    dataset, spec, context = inputs(algorithms)
    dataset.handle.loc[674:702, "value"] = 0.0
    result = search.search_forecasts(dataset, spec, context)
    assert [record.validation_score for record in result.candidates] == [0.0, 0.0]
    assert result.winner.record.algorithm == algorithms[0]["name"]


def test_search_emits_parent_trial_progress_and_preserves_evidence_on_sink_failure():
    dataset, spec, context = inputs([{"name": "naive.last"}])
    events = []
    result = search.search_forecasts(
        dataset, spec, context.model_copy(update={"event_recorder": events.append})
    )
    assert [(e.trial_id, e.event) for e in events] == [
        ("trial_0", "started"),
        ("trial_0", "succeeded"),
    ]
    assert events[-1].score == result.candidates[0].validation_score
    assert events[-1].progress_completed == 1 and events[-1].progress_total == 1
    assert events[-1].duration_seconds >= 0

    def fail(event):
        if event.event == "succeeded":
            raise RuntimeError("SENTINEL")

    with pytest.raises(search.SearchFailed) as caught:
        search.search_forecasts(dataset, spec, context.model_copy(update={"event_recorder": fail}))
    assert caught.value.error.path == "context.event_recorder"
    assert len(caught.value.result.candidates) == 1
    assert "SENTINEL" not in str(caught.value)
