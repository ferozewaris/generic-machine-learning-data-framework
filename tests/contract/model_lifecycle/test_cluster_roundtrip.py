import numpy as np
import pandas as pd
import pytest

from gmldf.automl.clustering_training import ClusteringTrainer
from gmldf.core.config import MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.model_lifecycle import local


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("clustering-bundle")
    frame = pd.DataFrame(
        {
            "record_id": range(100),
            "x": np.r_[np.linspace(-5, -4, 50), np.linspace(4, 5, 50)],
            "y": np.r_[np.linspace(-4, -3, 50), np.linspace(3, 4, 50)],
        }
    )
    source = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"record_id": "int64", "x": "float64", "y": "float64"}.items()
        ],
    ).with_handle(frame)
    spec = MLSpec.model_validate(
        {
            "task": "clustering",
            "features": ["x", "y"],
            "preprocessing": {"numeric": ["x", "y"], "scaler": "standard"},
            "algorithms": [{"name": "sklearn.kmeans", "parameters": {"n_clusters": 2}}],
            "evaluation": {"metric": "silhouette"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "holdout_internal",
                "validation_fraction": 0.2,
                "seed": 42,
                "row_id_column": "record_id",
                "max_assessment_rows": 100,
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
        allowed_capabilities=[c.id for c in ClusteringTrainer.capabilities]
        + [c.id for c in local.capabilities]
        + ["local_pickle_load"],
        artifact_saver=local.save,
    )
    return ClusteringTrainer().train(source, spec, context), source, context


def test_trusted_kmeans_load_reproduces_evaluated_assignments_without_fit(trained, monkeypatch):
    from sklearn.cluster import KMeans
    from sklearn.pipeline import Pipeline

    result, source, context = trained

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_during_load_or_prediction")

    monkeypatch.setattr(KMeans, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    loaded = local.load(result.model, context)
    predicted = loaded.predict(loaded.validate_features(source))
    assert predicted.model == result.model
    assert predicted.predictions.handle.equals(result.predictions.handle)
    assert predicted.predictions.handle["record_id"].to_list() == list(range(100))
    assert loaded.feature_signature == tuple(result.feature_signature)


def test_kmeans_loading_requires_roots_and_separate_pickle_permission(trained, monkeypatch):
    import pickle

    result, source, context = trained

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


def test_cluster_inference_rejects_duplicate_row_identity(trained):
    result, source, context = trained
    loaded = local.load(result.model, context)
    changed = source.handle.copy(deep=True)
    changed["record_id"] = 0
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        loaded.predict(loaded.validate_features(source.with_handle(changed)))


@pytest.mark.parametrize("field", ["fit_rows", "estimator", "population"])
def test_republished_cluster_with_inconsistent_fitted_state_or_population_rejects(trained, field):
    import pickle

    from gmldf.core.types import ArtifactRef
    from gmldf.model_lifecycle.bundles import checksum

    result, source, context = trained
    native = pickle.loads(result.pipeline.content)
    if field == "fit_rows":
        object.__setattr__(native, "fit_rows", native.fit_rows + 1)
    elif field == "estimator":
        native._estimator.cluster_centers_[0, 0] = np.nan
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
    assessment = result.assessment.model_copy(
        update={"model": reference, **({"row_count": 21} if field == "population" else {})}
    )
    changed = result.model_copy(
        update={
            "pipeline": payload,
            "model": reference,
            "evaluated_model": reference,
            "assessment": assessment,
        }
    )
    published = local.save(changed, context)
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        local.load(published, context)
