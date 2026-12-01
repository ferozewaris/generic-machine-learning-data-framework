from datetime import datetime, timezone

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity


def base():
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/artifacts",
        allowed_capabilities=["pandas_csv_read"],
    )


def test_host_context_binds_callbacks_limits_and_session_without_owning_it():
    from gmldf.execution.context import HostContext, bind_context

    class Session:
        def stop(self):
            pytest.fail("caller session stopped")

        def __repr__(self):
            pytest.fail("caller session exposed")

    session, events = Session(), []
    deadline = datetime.now(timezone.utc)
    host = HostContext(
        engine_session=session,
        session_engine="spark",
        deadline=deadline,
        cancelled=lambda: False,
        event_recorder=events.append,
        credential_resolver=lambda name: "value",
    )
    original = base()
    bound = bind_context(original, host, engine="spark")
    assert bound.engine_session is session
    assert original.engine_session is None
    assert bound.deadline == deadline and bound.cancelled() is False
    assert bound.credential_resolver("secret_ref") == "value"
    assert "engine_session" not in bound.model_dump_json()
    assert "engine_session" not in repr(bound)
    assert RunContext.model_validate_json(bound.model_dump_json()).engine_session is None


@pytest.mark.parametrize("engine", [None, "pandas", "unknown"])
def test_session_requires_explicit_matching_engine_without_touching_it(engine):
    from gmldf.execution.context import HostContext, bind_context

    with pytest.raises(FrameworkError) as caught:
        bind_context(
            base(), HostContext(engine_session=object(), session_engine=engine), engine="spark"
        )
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_host_allowlist_is_an_explicit_restriction_and_context_is_a_snapshot():
    from gmldf.execution.context import HostContext, bind_context

    allowed = []
    host = HostContext(allowed_capabilities=allowed)
    allowed.append("pandas_csv_read")
    assert bind_context(base(), host, engine="pandas").allowed_capabilities == []
