import hashlib

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity


def stream(callback):
    from gmldf.core.events import RunEvents

    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="git-revision",
            environment={"python": "3.11.18"},
        ),
        artifact_root="file:///artifacts",
        event_recorder=callback,
        credential_resolver=lambda *args: pytest.fail("telemetry resolved credentials"),
    )
    return RunEvents(context, engine="pandas", profile="local")


def test_events_bind_safe_provenance_and_fingerprint_dataset_versions():
    recorded = []
    events = stream(recorded.append)
    event = events.emit(
        "source_0", "started", dataset_versions={"raw": "snapshot-1", "unknown": None}
    )
    assert recorded == [event]
    assert event.identity.run_id == "run" and event.identity.attempt_id == "attempt"
    assert event.identity.config_digest == "sha256:" + "a" * 64
    assert event.identity.code_version == "git-revision"
    assert event.identity.environment == {"python": "3.11.18"}
    assert event.entry_point == "python"
    assert event.engine == "pandas" and event.runtime_profile == "local"
    assert event.timestamp.utcoffset().total_seconds() == 0
    assert event.dataset_versions == {
        "raw": "sha256:" + hashlib.sha256(b"snapshot-1").hexdigest(),
        "unknown": None,
    }
    assert "snapshot-1" not in event.model_dump_json()
    assert "handle" not in event.model_dump_json()


def test_trial_progress_and_output_commit_state_are_explicit_and_typed():
    recorded = []
    events = stream(recorded.append)
    trial = events.emit(
        "training",
        "succeeded",
        kind="trial",
        trial_id="trial_0",
        algorithm="naive.last",
        metric="mae",
        score=0.3,
        duration_seconds=0.5,
        progress_completed=1,
        progress_total=3,
    )
    committed = events.emit(
        "output_0",
        "committed",
        kind="output",
        output_id="predictions",
        commit_status="committed",
        duration_seconds=0.1,
    )
    assert trial.progress_completed == 1 and trial.progress_total == 3
    assert trial.duration_seconds == 0.5 and trial.score == 0.3
    assert committed.output_id == "predictions" and committed.commit_status == "committed"
    assert recorded == [trial, committed]


@pytest.mark.parametrize(
    "details",
    [
        {"raw_records": [{"secret": "SENTINEL"}]},
        {"duration_seconds": -1.0},
        {"progress_completed": 2, "progress_total": 1},
        {"progress_completed": 1},
        {"score": float("inf")},
        {"kind": "trial"},
        {"kind": "output"},
        {
            "kind": "trial",
            "trial_id": "trial_0",
            "algorithm": "https://user:SENTINEL@host/model",
            "metric": "mae",
        },
        {
            "kind": "trial",
            "trial_id": "trial_0",
            "algorithm": "naive.last",
            "metric": "https://host/?token=SENTINEL",
        },
    ],
)
def test_invalid_event_payloads_fail_safely_before_reaching_the_sink(details):
    recorded = []
    events = stream(recorded.append)
    with pytest.raises(FrameworkError) as caught:
        events.emit("stage", "succeeded", **details)
    assert caught.value.error.code == "EXECUTION_FAILED"
    assert "SENTINEL" not in str(caught.value)
    assert recorded == []


def test_recorder_failure_is_safe_and_disables_only_subsequent_recording():
    calls = []

    def fail(event):
        calls.append(event)
        raise RuntimeError("https://user:SENTINEL@host/?token=SENTINEL")

    events = stream(fail)
    with pytest.raises(FrameworkError) as caught:
        events.emit("stage", "started")
    assert caught.value.error.path == "context.event_recorder"
    assert "SENTINEL" not in str(caught.value)
    assert events.failure == caught.value.error
    assert events.emit("stage", "failed", error=caught.value.error) is None
    assert len(calls) == 1


def test_disabled_events_do_not_touch_credentials_or_construct_unused_records():
    events = stream(None)
    assert events.emit("stage", "started") is None
    assert events.failure is None


def test_event_size_is_bounded_before_delivery():
    recorded = []
    events = stream(recorded.append)
    versions = {f"dataset_{i}_" + "x" * 100: "snapshot" for i in range(6000)}
    with pytest.raises(FrameworkError) as caught:
        events.emit("source_0", "succeeded", dataset_versions=versions)
    assert caught.value.error.path == "context.event_recorder"
    assert recorded == []


def test_unknown_event_objects_are_not_stringified_during_rejection():
    class Untrusted:
        def __str__(self):
            pytest.fail("event stringified an unknown object")

        def __repr__(self):
            pytest.fail("event represented an unknown object")

    recorded = []
    with pytest.raises(FrameworkError):
        stream(recorded.append).emit("source_0", "started", raw_records=Untrusted())
    assert recorded == []


@pytest.mark.parametrize("kind", ["function", "callable_object", "generator", "sync_generator"])
def test_lazy_recorders_are_rejected_before_creating_unawaited_work(kind):
    async def asynchronous(event):
        pytest.fail("an asynchronous sink was invoked synchronously")

    class AsyncRecorder:
        async def __call__(self, event):
            pytest.fail("an asynchronous callable was invoked synchronously")

    async def generator(event):
        yield event

    def synchronous_generator(event):
        yield event

    callback = {
        "function": asynchronous,
        "callable_object": AsyncRecorder(),
        "generator": generator,
        "sync_generator": synchronous_generator,
    }[kind]
    with pytest.raises(FrameworkError) as caught:
        stream(callback)
    assert caught.value.error.path == "context.event_recorder"


@pytest.mark.parametrize("field", ["identity", "entry_point"])
def test_nested_recorders_cannot_spoof_the_bound_run_or_entry_point(field):
    recorded = []
    events = stream(recorded.append)
    original = events.emit("source_0", "started")
    updates = (
        {"identity": original.identity.model_copy(update={"run_id": "foreign"})}
        if field == "identity"
        else {"entry_point": "foreign"}
    )
    with pytest.raises(FrameworkError) as caught:
        events(original.model_copy(update=updates))
    assert caught.value.error.path == "context.event_recorder"
    assert recorded == [original]


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "iterator"])
def test_wrapped_lazy_results_are_rejected_without_silent_delivery(kind):
    import inspect

    created = []

    async def coroutine(event):
        pytest.fail("wrapped async work ran")

    def generator(event):
        yield event

    async def async_generator(event):
        yield event

    factories = {
        "coroutine": coroutine,
        "generator": generator,
        "async_generator": async_generator,
        "iterator": lambda event: iter([event]),
    }

    def wrapper(event):
        result = factories[kind](event)
        created.append(result)
        return result

    events = stream(wrapper)
    try:
        with pytest.raises(FrameworkError) as caught:
            events.emit("source_0", "started")
        assert events.failure == caught.value.error
        if kind == "coroutine":
            assert inspect.getcoroutinestate(created[0]) == inspect.CORO_CLOSED
        elif kind == "generator":
            assert inspect.getgeneratorstate(created[0]) == inspect.GEN_CLOSED
    finally:
        for result in created:
            if inspect.iscoroutine(result) or inspect.isgenerator(result):
                result.close()


def test_rejecting_a_running_awaitable_does_not_cancel_caller_owned_work():
    import asyncio

    async def scenario():
        release = asyncio.Event()

        async def caller_work():
            await release.wait()
            return "finished"

        task = asyncio.create_task(caller_work())
        await asyncio.sleep(0)
        try:
            with pytest.raises(FrameworkError):
                stream(lambda event: task).emit("source_0", "started")
            assert not task.done() and not task.cancelled()
        finally:
            release.set()
            assert await task == "finished"

    asyncio.run(scenario())


def test_events_accept_workflow_generated_prediction_dataset_aliases():
    events = stream(lambda event: None)
    record = events.emit("training", "succeeded", dataset_versions={"ml.test_predictions": None})
    assert record.dataset_versions == {"ml.test_predictions": None}
