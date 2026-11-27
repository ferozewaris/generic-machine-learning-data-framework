from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gmldf.core.types import ArtifactRef, ModelResolution, RunIdentity, RunResult


@pytest.mark.parametrize("retain", [False, True])
def test_model_resolution_requires_the_resolved_artifact_in_run_provenance(retain):
    now = datetime.now(timezone.utc)
    reference = ArtifactRef(
        uri="models:/example/1",
        version="1",
        kind="model",
        checksum="sha256:" + "a" * 64,
        producing_run_id="training",
    )
    values = dict(
        identity=RunIdentity(
            run_id="inference",
            attempt_id="attempt",
            config_digest="sha256:" + "b" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        status="succeeded",
        reason="completed",
        started_at=now,
        finished_at=now,
        model_resolution=ModelResolution(
            requested_uri="models:/example@candidate", model=reference
        ),
        artifacts=[reference] if retain else [],
    )
    if retain:
        result = RunResult(**values)
        assert (
            RunResult.model_validate_json(result.model_dump_json()).model_resolution.model
            == reference
        )
    else:
        with pytest.raises(ValidationError, match="resolved_model_artifact_required"):
            RunResult(**values)
