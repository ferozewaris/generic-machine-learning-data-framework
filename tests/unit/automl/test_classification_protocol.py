from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.preprocessing import PREPROCESS, FeatureSpec


def spec(**updates):
    values = {
        "task": "classification",
        "features": ["x", "category"],
        "target": "label",
        "algorithms": [{"name": "sklearn.logistic_regression"}],
        "evaluation": {"metric": "accuracy"},
        "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
        "split": {
            "method": "stratified_holdout",
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "seed": 42,
        },
    }
    values.update(updates)
    return MLSpec.model_validate(values)


def source():
    frame = pd.DataFrame(
        {
            "id": range(120),
            "x": pd.Series(range(120), dtype="Float64"),
            "category": ["a", "b"] * 60,
            "label": ["negative", "positive"] * 60,
        }
    )
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=120,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {
                "id": "int64",
                "x": "float64",
                "category": "string",
                "label": "string",
            }.items()
        ],
    ).with_handle(frame)


def context():
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[PREPROCESS.id],
    )


def test_stratified_holdout_membership_is_disjoint_complete_reproducible_and_proven():
    from gmldf.automl.classification import split_classification_data

    data = source()
    before = data.handle.copy(deep=True)
    split = split_classification_data(data, spec())
    again = split_classification_data(data, spec())
    parts = [split.train, split.validation, split.test]
    ids = [set(part.handle["id"]) for part in parts]
    assert [len(part.handle) for part in parts] == [72, 24, 24]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert set.union(*ids) == set(range(120))
    assert all(
        part.handle["label"].value_counts().to_dict()
        == {"negative": len(part.handle) // 2, "positive": len(part.handle) // 2}
        for part in parts
    )
    assert split.split_id == again.split_id and split.split_id.startswith("sha256:")
    assert split.train.handle.equals(again.train.handle)
    pd.testing.assert_frame_equal(data.handle, before)


@pytest.mark.parametrize(
    "updates",
    [
        {"task": "regression"},
        {"target": None},
        {"features": []},
        {"features": ["label"]},
        {"algorithms": [{"name": "statsmodels.arima"}]},
        {"evaluation": {"metric": "mae"}},
        {"evaluation": {"metric": "accuracy", "greater_is_better": False}},
        {
            "split": {
                "method": "stratified_holdout",
                "validation_fraction": 0.8,
                "test_fraction": 0.3,
                "seed": 42,
            }
        },
    ],
)
def test_classification_intent_rejects_invalid_or_incompatible_choices(updates):
    from gmldf.automl.classification import validate_classification_spec

    with pytest.raises((ConfigError, FrameworkError)):
        validate_classification_spec(spec(**updates))


@pytest.mark.parametrize(
    "labels",
    [
        [None] + ["negative", "positive"] * 59 + ["negative"],
        [float("nan")] * 120,
        [1.5] * 120,
        ["one"] * 120,
        ["rare"] + ["common"] * 119,
    ],
)
def test_classification_rejects_missing_non_discrete_or_insufficient_labels(labels):
    from gmldf.automl.classification import split_classification_data

    data = source()
    data.handle["label"] = labels
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_classification_data(data, spec())


def test_fold_preprocessing_fits_only_training_and_does_not_learn_validation_categories():
    from gmldf.automl.classification import fit_classification_fold, split_classification_data

    split = split_classification_data(source(), spec())
    validation = split.validation.handle.copy(deep=True)
    validation["x"] = 1_000_000.0
    validation["category"] = "unseen"
    changed = replace(split, validation=split.validation.with_handle(validation))
    features = FeatureSpec(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        scaler="standard",
        unknown_categories="ignore",
    )
    fitted, train, valid = fit_classification_fold(changed, features, context())
    assert train.shape == (72, 3) and valid.shape == (24, 3)
    assert not any("unseen" in column.name for column in fitted.feature_signature)
    expected = (1_000_000.0 - split.train.handle["x"].mean()) / split.train.handle["x"].std(ddof=0)
    valid = valid.toarray() if hasattr(valid, "toarray") else valid
    assert np.asarray(valid)[:, 0] == pytest.approx(np.full(24, expected))
    assert np.all(np.asarray(valid)[:, 1:] == 0)


def test_binary_probability_metrics_require_valid_shapes_probabilities_and_positive_label():
    from gmldf.automl.classification import classification_score

    actual = ["negative", "positive"]
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert (
        classification_score(
            actual, ["negative", "positive"], metric="accuracy", classes=("negative", "positive")
        )
        == 1.0
    )
    assert (
        classification_score(
            actual,
            probabilities,
            metric="roc_auc",
            classes=("negative", "positive"),
            positive_label="positive",
        )
        == 1.0
    )
    assert classification_score(
        actual, probabilities, metric="log_loss", classes=("negative", "positive")
    ) == pytest.approx(-np.log([0.9, 0.8]).mean())
    for bad in [
        np.array([[0.9, 0.2], [0.2, 0.8]]),
        np.array([[np.nan, 0.1], [0.2, 0.8]]),
        np.array([[1.2, -0.2], [0.2, 0.8]]),
    ]:
        with pytest.raises(FrameworkError, match="DATA_INVALID"):
            classification_score(actual, bad, metric="log_loss", classes=("negative", "positive"))
    with pytest.raises(ConfigError):
        classification_score(
            actual, probabilities, metric="roc_auc", classes=("negative", "positive")
        )
