import pickle

import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.preprocessing import PREPROCESS, FeatureSpec


def dataset():
    x = np.linspace(-2, 2, 100)
    frame = pd.DataFrame({"x": x, "category": ["a", "b"] * 50, "target": 3 * x - 2})
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"x": "float64", "category": "string", "target": "float64"}.items()
        ],
    ).with_handle(frame)


def context():
    from gmldf.automl.candidates.sklearn_regression import CAPABILITIES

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


@pytest.mark.parametrize("algorithm", ["sklearn.dummy_regressor", "sklearn.ridge"])
def test_native_regressor_fits_supplied_rows_and_roundtrips_without_refit(algorithm, monkeypatch):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    from gmldf.automl.candidates.sklearn_regression import fit_regressor

    source = dataset()
    before = source.handle.copy(deep=True)
    model = fit_regressor(
        source,
        target="target",
        features=features(),
        algorithm=algorithm,
        parameters={},
        context=context(),
    )
    assert model.fit_rows == 100 and model.preprocessing.input_signature == tuple(
        source.columns[:2]
    )
    predicted = model.predict(source)
    assert predicted.shape == (100,) and np.isfinite(predicted).all()
    if algorithm == "sklearn.ridge":
        assert np.mean((predicted - source.handle["target"]) ** 2) < 0.01
    else:
        assert predicted == pytest.approx(np.full(100, source.handle["target"].mean()))
    restored = pickle.loads(pickle.dumps(model, protocol=5))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_refit")

    monkeypatch.setattr(DummyRegressor, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    assert restored.predict(source) == pytest.approx(predicted, abs=0.0)
    changed = source.handle.copy(deep=True)
    changed["category"] = "unseen"
    assert np.isfinite(restored.predict(source.with_handle(changed))).all()
    pd.testing.assert_frame_equal(source.handle, before)


@pytest.mark.parametrize(
    "parameters",
    [{"alpha": 0.0}, {"alpha": True}, {"solver": "svd"}, {"max_iter": 0}, {"tol": float("nan")}],
)
def test_invalid_regressor_parameters_reject_before_fit(parameters, monkeypatch):
    from sklearn.linear_model import Ridge

    from gmldf.automl.candidates.sklearn_regression import fit_regressor

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_validation")

    monkeypatch.setattr(Ridge, "fit", forbidden)
    with pytest.raises(ConfigError):
        fit_regressor(
            dataset(),
            target="target",
            features=features(),
            algorithm="sklearn.ridge",
            parameters=parameters,
            context=context(),
        )


def test_regression_search_domains_keep_only_listed_algorithm_and_validated_overrides():
    from gmldf.automl.default_spaces import resolve_search

    spec = MLSpec.model_validate(
        {
            "task": "regression",
            "features": ["x"],
            "target": "target",
            "preprocessing": {"numeric": ["x"]},
            "algorithms": [
                {
                    "name": "sklearn.ridge",
                    "parameters": {"max_iter": 500},
                    "search_space": {"alpha": [0.5, 2.0]},
                }
            ],
            "evaluation": {"metric": "rmse"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0},
            "split": {
                "method": "random_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )
    domains = resolve_search(spec)
    assert len(domains) == 1 and domains[0].algorithm == "sklearn.ridge"
    assert domains[0].defaults_version == "sklearn.ridge.v1"
    assert domains[0].domain == {"alpha": [0.5, 2.0], "max_iter": [500], "tol": [0.0001]}


def test_regression_policy_and_unknown_candidate_never_fit(monkeypatch):
    from sklearn.linear_model import Ridge

    from gmldf.automl.candidates.sklearn_regression import fit_regressor

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected_fit")

    monkeypatch.setattr(Ridge, "fit", forbidden)
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        fit_regressor(
            dataset(),
            target="target",
            features=features(),
            algorithm="unknown",
            parameters={},
            context=context(),
        )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        fit_regressor(
            dataset(),
            target="target",
            features=features(),
            algorithm="sklearn.ridge",
            parameters={},
            context=context().model_copy(update={"allowed_capabilities": []}),
        )
