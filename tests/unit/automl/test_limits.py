from datetime import datetime, timedelta, timezone

import pytest

from gmldf.automl.workers import TrainingBudget, TrainingStopped
from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity


def context(**updates):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        **updates,
    )


def test_relative_budget_is_monotonic_and_reaches_expiry_at_the_exact_boundary():
    clock = [5.0]
    budget = TrainingBudget(context(), 10.0, clock=lambda: clock[0])
    assert budget.remaining() == 10.0
    clock[0] = 14.5
    budget.check()
    assert budget.remaining() == 0.5
    clock[0] = 15.0
    with pytest.raises(TrainingStopped) as caught:
        budget.check()
    assert caught.value.reason == "deadline"
    assert caught.value.error.code == "RESOURCE_LIMIT"
    assert budget.remaining() == 0.0


@pytest.mark.parametrize("absolute_seconds,expected", [(3, 3.0), (30, 10.0), (-1, 0.0)])
def test_context_absolute_deadline_can_only_shorten_the_run_budget(absolute_seconds, expected):
    now = datetime(2026, 11, 5, tzinfo=timezone.utc)
    budget = TrainingBudget(
        context(deadline=now + timedelta(seconds=absolute_seconds)),
        10.0,
        clock=lambda: 7.0,
        utc_now=lambda: now,
    )
    assert budget.remaining() == expected
    if expected == 0:
        with pytest.raises(TrainingStopped):
            budget.check()


def test_cancellation_is_distinct_from_deadline_and_checks_each_phase():
    cancelled = [False]
    budget = TrainingBudget(context(cancelled=lambda: cancelled[0]), 30.0, clock=lambda: 0.0)
    budget.check()
    cancelled[0] = True
    with pytest.raises(TrainingStopped) as caught:
        budget.check()
    assert caught.value.reason == "cancelled"


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan"), True, "30"])
def test_invalid_direct_budget_limits_reject(timeout):
    with pytest.raises(ConfigError):
        TrainingBudget(context(), timeout)


def test_failing_cancellation_callback_is_a_safe_fatal_error():
    def broken():
        raise ValueError("secret-callback-state")

    budget = TrainingBudget(context(cancelled=broken), 30.0)
    with pytest.raises(FrameworkError) as caught:
        budget.check()
    assert caught.value.error.code == "EXECUTION_FAILED"
    assert "secret-callback-state" not in str(caught.value)


@pytest.mark.parametrize("invalid", [None, 1, "yes"])
def test_cancellation_callback_must_return_a_boolean(invalid):
    budget = TrainingBudget(context(cancelled=lambda: invalid), 30.0)
    with pytest.raises(FrameworkError) as caught:
        budget.check()
    assert caught.value.error.code == "EXECUTION_FAILED"


def test_oversized_integer_timeout_is_a_controlled_config_failure():
    with pytest.raises(ConfigError):
        TrainingBudget(context(), 10**1000)


def forecast_inputs():
    import pandas as pd

    from gmldf.core.config import MLSpec
    from gmldf.core.types import ColumnSpec, DatasetRef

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
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    spec = MLSpec(
        task="forecasting",
        algorithms=[
            {"name": "naive.last"},
            {"name": "statsmodels.arima", "parameters": {"order": [0, 0, 0]}},
        ],
        evaluation={"metric": "mae"},
        tuning={"max_trials": 4, "timeout_seconds": 30.0, "seed": 42},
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
    return dataset, spec, context(allowed_capabilities=["pandas_naive_last", "pandas_arima"])


def test_search_reuses_consumed_budget_and_preserves_completed_trials(monkeypatch):
    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    clock = [0.0]
    budget = TrainingBudget(ctx, 30.0, clock=lambda: clock[0])
    clock[0] = 15.0
    original = search.run_in_worker

    def consume(function, *args, budget, **kwargs):
        result = original(function, *args, budget=budget, **kwargs)
        clock[0] = 30.0
        return result

    monkeypatch.setattr(search, "run_in_worker", consume)
    with pytest.raises(search.SearchStopped) as caught:
        search.search_forecasts(dataset, spec, ctx, budget=budget)
    assert caught.value.reason == "deadline"
    partial = caught.value.result
    assert partial.stop_reason == "deadline"
    assert len(partial.candidates) == 1
    assert partial.candidates[0].status == "succeeded"
    assert partial.winner.record.algorithm == "naive.last"
    assert budget.remaining() == 0.0


def test_expired_context_starts_no_worker_and_accesses_no_data(monkeypatch):
    from gmldf.automl import search, workers

    dataset, spec, ctx = forecast_inputs()
    ctx = ctx.model_copy(update={"deadline": datetime(2000, 1, 1, tzinfo=timezone.utc)})

    def unexpected(*args, **kwargs):
        raise AssertionError("process started after deadline")

    monkeypatch.setattr(workers.subprocess, "Popen", unexpected)
    with pytest.raises(search.SearchStopped) as caught:
        search.search_forecasts(dataset.with_handle(None), spec, ctx)
    assert caught.value.reason == "deadline"
    assert caught.value.result.candidates == ()
    assert caught.value.result.winner is None


@pytest.mark.parametrize(
    "code",
    [
        "POLICY_DENIED",
        "AUTH_FAILED",
        "DATA_INVALID",
        "RESOURCE_LIMIT",
        "CAPABILITY_UNSUPPORTED",
        "CONFIG_INVALID",
        "OUTPUT_INCOMPLETE",
    ],
)
def test_shared_or_fatal_errors_terminate_search_and_preserve_trial_evidence(code, monkeypatch):
    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise FrameworkError(code, path="ml.target")

    monkeypatch.setattr(search, "run_in_worker", fail)
    with pytest.raises(search.SearchFailed) as caught:
        search.search_forecasts(dataset, spec, ctx)
    assert caught.value.error.code == code
    assert len(calls) == 1
    assert caught.value.result.stop_reason == "failed"
    assert len(caught.value.result.candidates) == 1
    assert caught.value.result.candidates[0].error.code == code
    assert caught.value.result.candidates[0].fit_count is None
    assert caught.value.result.winner is None


@pytest.mark.parametrize("mode", ["cancelled", "callback_error"])
def test_search_stops_actual_worker_and_retains_interrupted_trial(tmp_path, monkeypatch, mode):
    import os

    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    marker = tmp_path / "search-worker.pid"

    def cancelled():
        if marker.exists():
            if mode == "callback_error":
                raise ValueError("secret-callback")
            return True
        return False

    ctx = ctx.model_copy(update={"cancelled": cancelled})
    code = f"""
import os, time
from pathlib import Path
marker = Path({str(marker)!r})
ready = marker.with_suffix('.pending')
ready.write_text(str(os.getpid()))
ready.replace(marker)
time.sleep(30)
"""
    original = search.run_in_worker

    def blocked(function, *args, budget, **kwargs):
        return original(exec, code, budget=budget)

    monkeypatch.setattr(search, "run_in_worker", blocked)
    error_type = search.SearchStopped if mode == "cancelled" else search.SearchFailed
    with pytest.raises(error_type) as caught:
        search.search_forecasts(dataset, spec, ctx)
    partial = caught.value.result
    assert len(partial.candidates) == 1
    assert partial.candidates[0].status == "failed"
    assert partial.candidates[0].fit_count is None
    assert partial.candidates[0].split_id is not None
    assert partial.winner is None
    if mode == "cancelled":
        assert caught.value.reason == partial.stop_reason == "cancelled"
        assert caught.value.worker_exitcode < 0
    else:
        assert partial.stop_reason == "failed"
        assert caught.value.error.path == "ml.cancellation"
        assert caught.value.error.code == "EXECUTION_FAILED"
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_host_callbacks_and_credentials_are_kept_out_of_worker_jobs():
    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    spec.algorithms = spec.algorithms[:1]
    ctx = ctx.model_copy(
        update={
            "credential_resolver": lambda _: "test-secret",
            "cancelled": lambda: False,
            "event_recorder": lambda _: None,
            "artifact_saver": lambda *args: None,
        }
    )
    result = search.search_forecasts(dataset, spec, ctx)
    assert len(result.candidates) == 1
    assert result.candidates[0].status == "succeeded"
    assert result.winner.record.algorithm == "naive.last"


def test_unsupported_worker_mode_rejects_before_shared_dataset_access(monkeypatch):
    from types import SimpleNamespace

    from gmldf.automl import search, workers

    dataset, spec, ctx = forecast_inputs()
    monkeypatch.setattr(workers, "os", SimpleNamespace(name="nt"))
    with pytest.raises(search.SearchFailed) as caught:
        search.search_forecasts(dataset.with_handle(None), spec, ctx)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "execution.worker"
    assert caught.value.result.candidates == ()


def test_supplied_budget_cannot_expand_configured_search_timeout():
    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    spec.tuning.timeout_seconds = 0.01
    budget = TrainingBudget(ctx, 30.0, clock=lambda: 0.0)
    with pytest.raises(ConfigError) as caught:
        search.search_forecasts(dataset, spec, ctx, budget=budget)
    assert caught.value.path == "ml.tuning.timeout_seconds"


@pytest.mark.parametrize("change", ["deadline", "cancellation"])
def test_supplied_budget_cannot_substitute_the_authoritative_context(change):
    from gmldf.automl import search

    dataset, spec, ctx = forecast_inputs()
    budget = TrainingBudget(ctx, 30.0, clock=lambda: 0.0)
    if change == "deadline":
        actual_context = ctx.model_copy(
            update={"deadline": datetime(2000, 1, 1, tzinfo=timezone.utc)}
        )
    else:
        actual_context = ctx.model_copy(update={"cancelled": lambda: True})
    with pytest.raises(ConfigError) as caught:
        search.search_forecasts(dataset, spec, actual_context, budget=budget)
    assert caught.value.path == "ml.tuning"


def test_shorter_budget_binding_preserves_consumed_time():
    clock = [5.0]
    ctx = context()
    budget = TrainingBudget(ctx, 15.0, clock=lambda: clock[0])
    clock[0] = 10.0
    budget.require_binding(ctx, 30.0)
    assert budget.remaining() == 10.0


def test_permission_denied_existence_probe_keeps_group_unconfirmed(monkeypatch):
    from types import SimpleNamespace

    from gmldf.automl import workers

    def denied(*args):
        raise PermissionError("probe denied")

    monkeypatch.setattr(workers.os, "killpg", denied)
    process = SimpleNamespace(pid=123456, poll=lambda: None)
    assert workers._signal_group(process, 0) is True
    assert workers._wait_group(process, 0.0) is False


@pytest.mark.parametrize("signum", [15, 9])
def test_permission_denied_termination_signal_remains_fatal(monkeypatch, signum):
    from types import SimpleNamespace

    from gmldf.automl import workers

    def denied(*args):
        raise PermissionError("private signal detail")

    monkeypatch.setattr(workers.os, "killpg", denied)
    with pytest.raises(FrameworkError) as caught:
        workers._signal_group(SimpleNamespace(pid=123456), signum)
    assert caught.value.error.code == "RESOURCE_LIMIT"
    assert caught.value.error.path == "ml.worker.stop"
    assert "private signal detail" not in str(caught.value)


def test_persistent_probe_denial_cannot_report_confirmed_stop(monkeypatch):
    from types import SimpleNamespace

    from gmldf.automl import workers

    def signal_group(pid, signum):
        if signum == 0:
            raise PermissionError("probe denied")

    monkeypatch.setattr(workers.os, "killpg", signal_group)
    monkeypatch.setattr(workers, "_wait_group", lambda *args: False)
    with pytest.raises(FrameworkError) as caught:
        workers._stop_process(SimpleNamespace(pid=123456, poll=lambda: None))
    assert not isinstance(caught.value, TrainingStopped)
    assert caught.value.error.path == "ml.worker.stop"
