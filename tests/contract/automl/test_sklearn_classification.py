import pickle

import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.preprocessing import PREPROCESS, FeatureSpec


def dataset():
    frame = pd.DataFrame(
        {
            "x": np.linspace(-2, 2, 100),
            "category": ["a", "b"] * 50,
            "label": ["no"] * 50 + ["yes"] * 50,
        }
    )
    return DatasetRef(
        id="train",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="category", dtype="string"),
            ColumnSpec(name="label", dtype="string"),
        ],
    ).with_handle(frame)


def context():
    from gmldf.automl.candidates.sklearn_classification import CAPABILITIES

    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[PREPROCESS.id, *[c.id for c in CAPABILITIES]],
    )


def features():
    return FeatureSpec(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        scaler="standard",
        unknown_categories="ignore",
    )


@pytest.mark.parametrize(
    "algorithm,parameters",
    [
        ("sklearn.dummy_classifier", {}),
        ("sklearn.logistic_regression", {"C": 1.0, "max_iter": 200, "tol": 0.0001}),
    ],
)
def test_native_classifier_fits_only_supplied_rows_and_roundtrips_without_refit(
    algorithm, parameters, monkeypatch
):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    from gmldf.automl.candidates.sklearn_classification import fit_classifier

    source = dataset()
    before = source.handle.copy(deep=True)
    model = fit_classifier(
        source,
        target="label",
        features=features(),
        algorithm=algorithm,
        parameters=parameters,
        context=context(),
    )
    assert model.classes == ("no", "yes") and model.fit_rows == 100
    labels = model.predict(source)
    probabilities = model.predict_proba(source)
    assert labels.shape == (100,) and probabilities.shape == (100, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (labels == source.handle["label"]).mean() >= (
        0.95 if algorithm.endswith("logistic_regression") else 0.5
    )
    restored = pickle.loads(pickle.dumps(model, protocol=5))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_refit")

    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    monkeypatch.setattr(DummyClassifier, "fit", forbidden)
    assert np.array_equal(restored.predict(source), labels)
    assert np.array_equal(restored.predict_proba(source), probabilities)
    changed = source.handle.copy(deep=True)
    changed["category"] = "unseen"
    assert restored.predict(source.with_handle(changed)).shape == (100,)
    pd.testing.assert_frame_equal(source.handle, before)


@pytest.mark.parametrize(
    "parameters",
    [{"C": 0.0}, {"C": True}, {"solver": "liblinear"}, {"max_iter": 0}, {"tol": float("nan")}],
)
def test_invalid_candidate_params_reject_before_fitting(parameters, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    from gmldf.automl.candidates.sklearn_classification import fit_classifier

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_validation")

    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    with pytest.raises(ConfigError):
        fit_classifier(
            dataset(),
            target="label",
            features=features(),
            algorithm="sklearn.logistic_regression",
            parameters=parameters,
            context=context(),
        )


def test_unknown_candidate_and_policy_do_not_fit(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    from gmldf.automl.candidates.sklearn_classification import fit_classifier

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected_fit")

    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        fit_classifier(
            dataset(),
            target="label",
            features=features(),
            algorithm="installed.but.unlisted",
            parameters={},
            context=context(),
        )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        fit_classifier(
            dataset(),
            target="label",
            features=features(),
            algorithm="sklearn.logistic_regression",
            parameters={},
            context=context().model_copy(update={"allowed_capabilities": []}),
        )


def test_classification_search_domains_are_explicit_versioned_and_overridable():
    from gmldf.automl.default_spaces import resolve_search

    spec = MLSpec.model_validate(
        {
            "task": "classification",
            "target": "label",
            "features": ["x"],
            "algorithms": [
                {
                    "name": "sklearn.logistic_regression",
                    "parameters": {"max_iter": 300},
                    "search_space": {"C": [0.25, 2.0]},
                }
            ],
            "evaluation": {"metric": "accuracy"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0},
            "split": {
                "method": "stratified_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )
    domains = resolve_search(spec)
    assert len(domains) == 1 and domains[0].algorithm == "sklearn.logistic_regression"
    assert domains[0].defaults_version == "sklearn.logistic_regression.v1"
    assert domains[0].domain == {"C": [0.25, 2.0], "max_iter": [300], "tol": [0.0001]}


def test_native_multiclass_probabilities_follow_stored_class_order():
    from gmldf.automl.candidates.sklearn_classification import fit_classifier

    source = dataset()
    source.handle["label"] = ["a"] * 33 + ["b"] * 34 + ["c"] * 33
    model = fit_classifier(
        source,
        target="label",
        features=features(),
        algorithm="sklearn.logistic_regression",
        parameters={},
        context=context(),
    )
    assert model.classes == ("a", "b", "c")
    probabilities = model.predict_proba(source)
    assert probabilities.shape == (100, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (model.predict(source) == source.handle["label"]).mean() >= 0.95


def test_nonconverged_native_candidate_fails_explicitly():
    from gmldf.automl.candidates.sklearn_classification import fit_classifier

    with pytest.raises(FrameworkError, match="EXECUTION_FAILED"):
        fit_classifier(
            dataset(),
            target="label",
            features=features(),
            algorithm="sklearn.logistic_regression",
            parameters={"max_iter": 1, "tol": 1e-12},
            context=context(),
        )
