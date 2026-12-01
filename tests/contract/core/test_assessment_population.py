import json

import pytest
from pydantic import ValidationError

from gmldf.core.types import ArtifactRef, Assessment


def values():
    return {
        "model": ArtifactRef(
            uri="memory://run/model",
            version="v1",
            kind="model",
            checksum="sha256:" + "a" * 64,
            producing_run_id="run",
        ),
        "metric": "silhouette",
        "greater_is_better": True,
        "validation_score": 0.9,
    }


def test_assessment_population_is_explicit_typed_and_serializable():
    result = Assessment(
        **values(), protocol="holdout_internal", row_count=20, split_id="sha256:" + "b" * 64
    )
    encoded = json.loads(result.model_dump_json())
    assert encoded["protocol"] == "holdout_internal" and encoded["row_count"] == 20
    assert encoded["split_id"] == "sha256:" + "b" * 64 and encoded["test_score"] is None


def test_existing_assessment_json_does_not_gain_empty_population_fields():
    assert set(Assessment(**values()).model_dump()) == {
        "model",
        "metric",
        "greater_is_better",
        "validation_score",
        "test_score",
    }


@pytest.mark.parametrize(
    "population",
    [
        {"protocol": "holdout_internal"},
        {"row_count": 20, "split_id": "sha256:" + "b" * 64},
        {"protocol": "holdout_internal", "row_count": 0, "split_id": "sha256:" + "b" * 64},
    ],
)
def test_incomplete_or_invalid_assessment_population_is_rejected(population):
    with pytest.raises(ValidationError):
        Assessment(**values(), **population)
