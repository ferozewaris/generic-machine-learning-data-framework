import numpy as np
import pandas as pd
import pytest

from gmldf.automl.regression_training import RegressionTrainer
from gmldf.core.config import MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.model_lifecycle import local


@pytest.fixture(scope="module", params=["sklearn.dummy_regressor", "sklearn.ridge"])
def trained(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("regressor-bundle")
    x = np.linspace(-2, 2, 100)
    frame = pd.DataFrame({"x": x, "category": ["a", "b"] * 50, "target": 3 * x - 2})
    source = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"x": "float64", "category": "string", "target": "float64"}.items()
        ],
    ).with_handle(frame)
    spec = MLSpec.model_validate(
        {
            "task": "regression",
            "features": ["x", "category"],
            "target": "target",
            "preprocessing": {
                "numeric": ["x"],
                "categorical": ["category"],
                "scaler": "standard",
                "unknown_categories": "ignore",
            },
            "algorithms": [{"name": request.param}],
            "evaluation": {"metric": "rmse"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
            "split": {
                "method": "random_holdout",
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
        allowed_capabilities=[c.id for c in RegressionTrainer.capabilities]
        + [c.id for c in local.capabilities]
        + ["local_pickle_load"],
        artifact_saver=local.save,
    )
    return RegressionTrainer().train(source, spec, context), context


def inputs(result):
    frame = pd.DataFrame({"x": [-1.0, 0.0, 1.0], "category": ["a", "unseen", "b"]})
    return DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(frame)


def test_trusted_regressor_load_and_prediction_do_not_fit(trained, monkeypatch):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    result, context = trained

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_refit")

    monkeypatch.setattr(DummyRegressor, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    loaded = local.load(result.model, context)
    prediction = loaded.predict(inputs(result))
    again = local.load(result.model, context).predict(inputs(result))
    assert prediction.model == again.model == result.model
    assert prediction.predictions.handle.equals(again.predictions.handle)
    assert loaded.feature_signature == tuple(result.feature_signature)
    assert prediction.predictions.columns == [
        ColumnSpec(name="prediction", dtype="float64", nullable=False)
    ]
    assert (
        prediction.predictions.row_count == 3
        and np.isfinite(prediction.predictions.handle["prediction"]).all()
    )


def test_regressor_requires_approved_roots_and_separate_pickle_permission(trained, monkeypatch):
    import pickle

    result, context = trained

    def forbidden(*args, **kwargs):
        raise AssertionError("pickle_without_permission")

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


@pytest.mark.parametrize("field", ["fit_rows", "estimator"])
def test_republished_regressor_with_inconsistent_fitted_state_is_rejected(trained, field):
    import pickle

    from gmldf.core.types import ArtifactRef
    from gmldf.model_lifecycle.bundles import checksum

    result, context = trained
    native = pickle.loads(result.pipeline.content)
    if field == "fit_rows":
        object.__setattr__(native, "fit_rows", native.fit_rows + 1)
    elif native.algorithm == "sklearn.dummy_regressor":
        native._estimator.strategy = "median"
    else:
        native._estimator.alpha = 999.0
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
