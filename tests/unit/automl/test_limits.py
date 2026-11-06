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
