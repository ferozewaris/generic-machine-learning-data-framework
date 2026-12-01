import json

import pytest
from pydantic import ValidationError


def fold(index=0):
    return {
        "fold_id": f"fold_{index}",
        "split_id": "sha256:" + str(index) * 64,
        "score": 0.25,
        "train_rows": 20,
        "validation_rows": 10,
    }


def test_cv_evidence_counts_fits_separately_and_remains_optional_for_legacy_trials():
    from gmldf.core.types import CandidateRecord

    legacy = CandidateRecord(
        trial_id="trial_0",
        algorithm="sklearn.ridge",
        status="succeeded",
        parameters={"alpha": 1.0},
        validation_score=0.25,
        fit_count=1,
    )
    assert "fold_scores" not in legacy.model_dump_json()
    record = CandidateRecord.model_validate(
        {**legacy.model_dump(), "fit_count": 2, "fold_scores": [fold(0), fold(1)]}
    )
    assert len(record.fold_scores) == 2 and record.fit_count == 2
    assert record.fold_scores[0].train_rows == 20
    assert CandidateRecord.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    "change",
    [
        "nonfinite",
        "empty_train",
        "incomplete_time",
        "overlap_time",
        "duplicate_folds",
        "incorrect_fit_count",
    ],
)
def test_invalid_cv_evidence_cannot_claim_successful_complete_fits(change):
    from gmldf.core.types import CandidateRecord

    values = {
        "trial_id": "trial_0",
        "algorithm": "sklearn.ridge",
        "status": "succeeded",
        "parameters": {},
        "validation_score": 0.25,
        "fit_count": 2,
        "fold_scores": [fold(0), fold(1)],
    }
    if change == "nonfinite":
        values["fold_scores"][0]["score"] = float("nan")
    elif change == "empty_train":
        values["fold_scores"][0]["train_rows"] = 0
    elif change in {"incomplete_time", "overlap_time"}:
        values["fold_scores"][0]["train_cutoff"] = "2024-01-20T00:00:00Z"
        if change == "overlap_time":
            values["fold_scores"][0].update(
                validation_start="2024-01-19T00:00:00Z", validation_end="2024-01-21T00:00:00Z"
            )
    elif change == "duplicate_folds":
        values["fold_scores"][1] = fold(0)
    else:
        values["fit_count"] = 1
    with pytest.raises(ValidationError):
        CandidateRecord.model_validate_json(json.dumps(values))
