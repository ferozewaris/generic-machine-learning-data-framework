import pickle

import numpy as np
import pandas as pd
import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, DatasetRef
from gmldf.model_lifecycle import local
from gmldf.model_lifecycle.bundles import checksum


@pytest.fixture(scope="module", params=["classification", "regression"])
def xgb_bundle(request, tmp_path_factory):
    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.core.config import MLSpec
    from gmldf.core.types import RunContext, RunIdentity

    task = request.param
    root = tmp_path_factory.mktemp("xgb-bundle")
    x = np.linspace(-2, 2, 120)
    data = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=120,
        columns=[
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="target", dtype="string" if task == "classification" else "float64"),
        ],
    ).with_handle(
        pd.DataFrame(
            {
                "x": x,
                "target": ["no"] * 60 + ["yes"] * 60 if task == "classification" else 3 * x - 2,
            }
        )
    )
    spec = MLSpec.model_validate(
        {
            "task": task,
            "features": ["x"],
            "target": "target",
            "preprocessing": {"numeric": ["x"]},
            "algorithms": [
                {
                    "name": "xgboost.classifier"
                    if task == "classification"
                    else "xgboost.regressor",
                    "parameters": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2},
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "split": {
                "method": "stratified_holdout" if task == "classification" else "random_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
        }
    )
    trainer = ClassificationTrainer() if task == "classification" else RegressionTrainer()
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
        allowed_capabilities=[c.id for c in trainer.capabilities]
        + [c.id for c in local.capabilities]
        + ["local_pickle_load"],
        artifact_saver=local.save,
    )
    return trainer.train(data, spec, context), context


def test_trusted_xgboost_roundtrip_preserves_fitted_predictions_without_fit(
    xgb_bundle, monkeypatch
):
    from sklearn.pipeline import Pipeline

    from gmldf.automl.candidates.xgboost import native_xgboost

    result, context = xgb_bundle
    inputs = DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(pd.DataFrame({"x": [-1.0, 0.0, 1.0]}))
    expected = pickle.loads(result.pipeline.content).predict(inputs)

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(native_xgboost(), "train", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    loaded = local.load(result.model, context)
    predicted = loaded.predict(inputs)
    assert predicted.model == result.model and loaded.feature_signature == tuple(
        result.feature_signature
    )
    assert np.array_equal(predicted.predictions.handle["prediction"].to_numpy(), expected)
    if result.pipeline.task == "classification":
        assert loaded.classes == ("no", "yes")
        assert np.allclose(
            predicted.predictions.handle[["probability_0", "probability_1"]].sum(axis=1), 1.0
        )


def test_xgboost_load_requires_root_and_pickle_permission_before_deserialization(
    xgb_bundle, monkeypatch
):
    result, context = xgb_bundle

    def forbidden(*args, **kwargs):
        raise AssertionError("unapproved_pickle")

    monkeypatch.setattr(pickle, "loads", forbidden)
    for denied in [
        context.model_copy(update={"trusted_artifact_roots": []}),
        context.model_copy(
            update={
                "allowed_capabilities": [
                    c for c in context.allowed_capabilities if c != "local_pickle_load"
                ]
            }
        ),
    ]:
        with pytest.raises(FrameworkError, match="POLICY_DENIED"):
            local.load(result.model, denied)


@pytest.mark.parametrize("field", ["fit_rows", "seed", "booster", "parameters", "classes"])
def test_xgboost_loader_rejects_republished_inconsistent_native_state(xgb_bundle, field):
    result, context = xgb_bundle
    native = pickle.loads(result.pipeline.content)
    if field == "booster":
        native._booster.set_param({"device": "cpu", "nthread": 8})
    else:
        value = {
            "fit_rows": native.fit_rows + 1,
            "seed": 7,
            "parameters": {**native.parameters, "max_depth": 20},
            "classes": ("bad", "labels"),
        }[field]
        object.__setattr__(native, field, value)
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
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        local.load(local.save(changed, context), context)
