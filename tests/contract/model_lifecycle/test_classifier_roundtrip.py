import numpy as np
import pandas as pd
import pytest

from gmldf.automl.classification_training import ClassificationTrainer
from gmldf.core.config import MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.model_lifecycle import local


@pytest.fixture(scope="module", params=["sklearn.dummy_classifier", "sklearn.logistic_regression"])
def trained(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("classifier-bundle")
    frame = pd.DataFrame(
        {
            "x": np.linspace(-2, 2, 100),
            "category": ["a", "b"] * 50,
            "label": ["no"] * 50 + ["yes"] * 50,
        }
    )
    source = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"x": "float64", "category": "string", "label": "string"}.items()
        ],
    ).with_handle(frame)
    spec = MLSpec.model_validate(
        {
            "task": "classification",
            "features": ["x", "category"],
            "target": "label",
            "preprocessing": {
                "numeric": ["x"],
                "categorical": ["category"],
                "scaler": "standard",
                "unknown_categories": "ignore",
            },
            "algorithms": [{"name": request.param}],
            "evaluation": {"metric": "accuracy"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
            "split": {
                "method": "stratified_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=root.as_uri(),
        trusted_artifact_roots=[root.as_uri()],
        allowed_capabilities=[c.id for c in ClassificationTrainer.capabilities]
        + [c.id for c in local.capabilities]
        + ["local_pickle_load"],
        artifact_saver=local.save,
    )
    return ClassificationTrainer().train(source, spec, context), context


def inputs(result):
    frame = pd.DataFrame({"x": [-1.0, 0.0, 1.0], "category": ["a", "unseen", "b"]})
    return DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(frame)


def test_public_trusted_classifier_load_predicts_without_any_fit_and_keeps_signature(
    trained, monkeypatch
):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    result, context = trained

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_during_load_or_inference")

    monkeypatch.setattr(DummyClassifier, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    loaded = local.load(result.model, context)
    data = inputs(result)
    first = loaded.predict(loaded.validate_features(data))
    second = local.load(result.model, context).predict(data)
    assert first.model == second.model == result.model
    assert loaded.feature_signature == tuple(result.feature_signature)
    assert first.predictions.handle.equals(second.predictions.handle)
    assert first.predictions.row_count == 3
    assert first.predictions.handle.columns.to_list() == [
        "prediction",
        "probability_0",
        "probability_1",
    ]
    assert np.allclose(
        first.predictions.handle[["probability_0", "probability_1"]].sum(axis=1), 1.0
    )


def test_classifier_loading_requires_separate_pickle_permission_before_deserializing(
    trained, monkeypatch
):
    import pickle

    result, context = trained

    def forbidden(*args, **kwargs):
        raise AssertionError("pickle_without_permission")

    monkeypatch.setattr(pickle, "loads", forbidden)
    denied = context.model_copy(
        update={
            "allowed_capabilities": [
                c for c in context.allowed_capabilities if c != "local_pickle_load"
            ]
        }
    )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        local.load(result.model, denied)


def test_classifier_loading_requires_approved_roots(trained):
    result, context = trained
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        local.load(result.model, context.model_copy(update={"trusted_artifact_roots": []}))


@pytest.mark.parametrize("field", ["fit_rows", "estimator"])
def test_republished_classifier_with_inconsistent_fitted_state_is_rejected(trained, field):
    import pickle

    from gmldf.core.types import ArtifactRef
    from gmldf.model_lifecycle.bundles import checksum

    result, context = trained
    native = pickle.loads(result.pipeline.content)
    if field == "fit_rows":
        object.__setattr__(native, "fit_rows", native.fit_rows + 1)
    elif native.algorithm == "sklearn.dummy_classifier":
        native._estimator.strategy = "most_frequent"
    else:
        native._estimator.C = 999.0
    content = pickle.dumps(native, protocol=5)
    payload = result.pipeline.model_copy(update={"checksum": checksum(content)}).with_content(
        content
    )
    reference = ArtifactRef(
        uri="memory://run/changed",
        kind="model",
        version=payload.checksum,
        checksum=payload.checksum,
        producing_run_id="run",
    )
    changed = result.model_copy(
        update={
            "pipeline": payload,
            "model": reference,
            "evaluated_model": reference,
            "assessment": result.assessment.model_copy(update={"model": reference}),
        }
    )
    published = local.save(changed, context)
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        local.load(published, context)


def test_probability_columns_have_public_serializable_class_mapping(trained):
    result, context = trained
    assert result.pipeline.class_labels == ["no", "yes"]
    assert local.load(result.model, context).classes == ("no", "yes")
    assert result.model_dump(mode="json")["pipeline"]["class_labels"] == ["no", "yes"]
