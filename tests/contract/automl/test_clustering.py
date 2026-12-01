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
            "record_id": range(100),
            "x": np.r_[np.linspace(-5, -4, 50), np.linspace(4, 5, 50)],
            "y": np.r_[np.linspace(-4, -3, 50), np.linspace(3, 4, 50)],
        }
    )
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"record_id": "int64", "x": "float64", "y": "float64"}.items()
        ],
    ).with_handle(frame)


def features():
    return FeatureSpec(features=["x", "y"], numeric=["x", "y"], scaler="standard")


def context():
    from gmldf.automl.candidates.sklearn_clustering import CAPABILITIES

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


def test_kmeans_preserves_row_identity_and_roundtrips_without_any_fit(monkeypatch):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from sklearn.pipeline import Pipeline

    from gmldf.automl.candidates.sklearn_clustering import fit_kmeans

    data = dataset()
    before = data.handle.copy(deep=True)
    model = fit_kmeans(
        data,
        features=features(),
        row_id_column="record_id",
        parameters={"n_clusters": 2},
        seed=42,
        context=context(),
    )
    assert model.fit_rows == 100 and model.seed == 42
    assert [c.name for c in model.input_signature] == ["record_id", "x", "y"]
    assert not model.input_signature[0].nullable
    labels = model.predict(data)
    assert adjusted_rand_score([0] * 50 + [1] * 50, labels) == 1.0
    result = model.assignments(data)
    assert result.handle["record_id"].to_list() == list(range(100))
    assert result.handle["cluster"].to_list() == labels.tolist()
    restored = pickle.loads(pickle.dumps(model, protocol=5))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    assert restored.assignments(data).handle.equals(result.handle)
    changed = data.handle.copy(deep=True)
    changed["record_id"] = range(1000, 1100)
    assert np.array_equal(restored.predict(data.with_handle(changed)), labels)
    assert restored.assignments(data.with_handle(changed)).handle["record_id"].to_list() == list(
        range(1000, 1100)
    )
    pd.testing.assert_frame_equal(data.handle, before)


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_clusters": 1},
        {"n_clusters": True},
        {"n_init": 0},
        {"max_iter": 0},
        {"tol": float("nan")},
        {"arbitrary_class": "X"},
    ],
)
def test_kmeans_invalid_parameters_reject_before_fit(parameters, monkeypatch):
    from sklearn.cluster import KMeans

    from gmldf.automl.candidates.sklearn_clustering import fit_kmeans

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_validation")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    with pytest.raises(ConfigError):
        fit_kmeans(
            dataset(),
            features=features(),
            row_id_column="record_id",
            parameters=parameters,
            seed=42,
            context=context(),
        )


def test_kmeans_duplicate_identity_and_policy_do_not_fit(monkeypatch):
    from sklearn.cluster import KMeans

    from gmldf.automl.candidates.sklearn_clustering import fit_kmeans

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected_fit")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    data = dataset()
    data.handle["record_id"] = 0
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        fit_kmeans(
            data,
            features=features(),
            row_id_column="record_id",
            parameters={},
            seed=42,
            context=context(),
        )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        fit_kmeans(
            dataset(),
            features=features(),
            row_id_column="record_id",
            parameters={},
            seed=42,
            context=context().model_copy(update={"allowed_capabilities": []}),
        )


def test_kmeans_domains_are_versioned_and_only_explicit_overrides_are_used():
    from gmldf.automl.default_spaces import resolve_search

    spec = MLSpec.model_validate(
        {
            "task": "clustering",
            "features": ["x", "y"],
            "preprocessing": {"numeric": ["x", "y"]},
            "algorithms": [
                {
                    "name": "sklearn.kmeans",
                    "parameters": {"n_init": 5},
                    "search_space": {"n_clusters": [2, 3]},
                }
            ],
            "evaluation": {"metric": "silhouette"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "holdout_internal",
                "validation_fraction": 0.2,
                "seed": 42,
                "row_id_column": "record_id",
                "max_assessment_rows": 100,
            },
        }
    )
    domain = resolve_search(spec)
    assert len(domain) == 1 and domain[0].defaults_version == "sklearn.kmeans.v1"
    assert domain[0].domain == {
        "n_clusters": [2, 3],
        "n_init": [5],
        "max_iter": [300],
        "tol": [0.0001],
    }


@pytest.mark.parametrize("seed", [-1, 2**32, True])
def test_kmeans_invalid_seed_rejects_before_fit(seed, monkeypatch):
    from sklearn.cluster import KMeans

    from gmldf.automl.candidates.sklearn_clustering import fit_kmeans

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_seed_validation")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    with pytest.raises(ConfigError):
        fit_kmeans(
            dataset(),
            features=features(),
            row_id_column="record_id",
            parameters={},
            seed=seed,
            context=context(),
        )


def test_collapsed_kmeans_fit_fails_instead_of_publishing_a_degenerate_model():
    from gmldf.automl.candidates.sklearn_clustering import fit_kmeans

    data = dataset()
    data.handle["x"] = 0.0
    data.handle["y"] = 0.0
    with pytest.raises(FrameworkError, match="EXECUTION_FAILED"):
        fit_kmeans(
            data,
            features=features(),
            row_id_column="record_id",
            parameters={"n_clusters": 2},
            seed=42,
            context=context(),
        )
