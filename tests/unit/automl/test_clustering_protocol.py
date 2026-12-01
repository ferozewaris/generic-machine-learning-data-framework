import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef


def spec(**updates):
    values = {
        "task": "clustering",
        "features": ["x", "y"],
        "preprocessing": {"numeric": ["x", "y"]},
        "algorithms": [{"name": "sklearn.kmeans"}],
        "evaluation": {"metric": "silhouette"},
        "tuning": {"max_trials": 3, "timeout_seconds": 30.0, "seed": 42},
        "split": {
            "method": "holdout_internal",
            "validation_fraction": 0.2,
            "seed": 42,
            "row_id_column": "record_id",
            "max_assessment_rows": 100,
        },
    }
    values.update(updates)
    return MLSpec.model_validate(values)


def source():
    frame = pd.DataFrame(
        {
            "record_id": range(20),
            "x": [-5.0 + i * 0.01 for i in range(10)] + [5.0 + i * 0.01 for i in range(10)],
            "y": [-4.0 + i * 0.01 for i in range(10)] + [4.0 + i * 0.01 for i in range(10)],
        }
    )
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=20,
        columns=[
            ColumnSpec(name=n, dtype=d)
            for n, d in {"record_id": "int64", "x": "float64", "y": "float64"}.items()
        ],
    ).with_handle(frame)


def test_clustering_holdout_has_explicit_assessment_bounds_and_preserves_unique_row_identity():
    from gmldf.automl.clustering import split_clustering_data

    data = source()
    before = data.handle.copy(deep=True)
    split = split_clustering_data(data, spec())
    assert split.train.row_count == 16 and split.assessment.row_count == 4
    training = set(split.train.handle["record_id"])
    assessed = set(split.assessment.handle["record_id"])
    assert not training & assessed and training | assessed == set(range(20))
    assert split.row_id_column == "record_id" and split.protocol == "holdout_internal"
    assert split.split_id == split_clustering_data(data, spec()).split_id
    pd.testing.assert_frame_equal(data.handle, before)


@pytest.mark.parametrize(
    "updates",
    [
        {"task": "classification"},
        {"features": []},
        {"features": ["record_id", "x"]},
        {"evaluation": {"metric": "accuracy"}},
        {"evaluation": {"metric": "silhouette", "greater_is_better": False}},
        {"algorithms": [{"name": "sklearn.agglomerative_clustering"}]},
        {"target": "ground_truth"},
        {
            "split": {
                "method": "holdout_internal",
                "validation_fraction": 0.2,
                "seed": 42,
                "row_id_column": "record_id",
            }
        },
    ],
)
def test_clustering_intent_and_assessment_are_explicit(updates):
    from gmldf.automl.clustering import validate_clustering_spec

    with pytest.raises((FrameworkError, ConfigError)):
        validate_clustering_spec(spec(**updates))


@pytest.mark.parametrize("ids", [[0] * 20, [None] + list(range(1, 20))])
def test_clustering_rejects_missing_or_duplicate_row_ids(ids):
    from gmldf.automl.clustering import split_clustering_data

    data = source()
    data.handle["record_id"] = ids
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_clustering_data(data, spec())


def test_clustering_rejects_oversize_assessment_before_fitting():
    from gmldf.automl.clustering import split_clustering_data

    values = spec().model_dump()
    values["split"]["max_assessment_rows"] = 3
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        split_clustering_data(source(), MLSpec.model_validate(values))


@pytest.mark.parametrize(
    "metric,minimum,maximum",
    [
        ("silhouette", 0.95, 1.0),
        ("calinski_harabasz", 100.0, float("inf")),
        ("davies_bouldin", 0.0, 0.05),
        ("adjusted_rand_score", 1.0, 1.0),
    ],
)
def test_clustering_reports_internal_or_explicit_external_label_metrics(metric, minimum, maximum):
    from gmldf.automl.clustering import clustering_score

    data = source().handle[["x", "y"]].to_numpy()
    labels = np.array([0] * 10 + [1] * 10)
    score = clustering_score(
        data,
        labels,
        metric=metric,
        external_labels=labels if metric == "adjusted_rand_score" else None,
    )
    assert np.isfinite(score) and minimum <= score <= maximum


@pytest.mark.parametrize(
    "assignments",
    [np.zeros(20, dtype=int), np.arange(20), np.array([-1] * 10 + [0] * 10), np.array([0, 1])],
)
def test_degenerate_or_invalid_cluster_assignments_reject(assignments):
    from gmldf.automl.clustering import clustering_score

    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        clustering_score(source().handle[["x", "y"]].to_numpy(), assignments, metric="silhouette")


def test_external_label_metric_requires_explicit_labels_and_protocol():
    from gmldf.automl.clustering import clustering_score, validate_clustering_spec

    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        clustering_score(
            source().handle[["x", "y"]].to_numpy(),
            np.array([0] * 10 + [1] * 10),
            metric="adjusted_rand_score",
        )
    with pytest.raises(ConfigError):
        validate_clustering_spec(spec(evaluation={"metric": "adjusted_rand_score"}))


def test_nonfinite_clustering_features_and_sparse_unsupported_metric_are_not_silently_converted():
    from scipy.sparse import csr_matrix

    from gmldf.automl.clustering import clustering_score

    data = source().handle[["x", "y"]].to_numpy(copy=True)
    data[0, 0] = np.inf
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        clustering_score(data, np.array([0] * 10 + [1] * 10), metric="silhouette")
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        clustering_score(
            csr_matrix(source().handle[["x", "y"]].to_numpy()),
            np.array([0] * 10 + [1] * 10),
            metric="davies_bouldin",
        )


def test_explicit_external_holdout_preserves_ground_truth_without_using_it_as_features():
    from gmldf.automl.clustering import clustering_features, split_clustering_data

    data = source()
    data.handle["truth"] = ["left"] * 10 + ["right"] * 10
    data = data.model_copy(
        update={"columns": [*data.columns, ColumnSpec(name="truth", dtype="string")]}
    )
    values = spec().model_dump()
    values.update(target="truth", evaluation={"metric": "adjusted_rand_score"})
    values["split"]["method"] = "holdout_external"
    config = MLSpec.model_validate(values)
    split = split_clustering_data(data, config)
    assert split.protocol == "holdout_external" and split.label_column == "truth"
    assert set(split.assessment.handle["truth"]) == {"left", "right"}
    assert clustering_features(config).features == ["x", "y"]


def test_nonfinite_metric_result_fails_without_fabricating_a_score(monkeypatch):
    from sklearn import metrics

    from gmldf.automl.clustering import clustering_score

    monkeypatch.setattr(metrics, "silhouette_score", lambda *args, **kwargs: float("nan"))
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        clustering_score(
            source().handle[["x", "y"]].to_numpy(),
            np.array([0] * 10 + [1] * 10),
            metric="silhouette",
        )
