import pytest
from test_clustering import context as candidate_context
from test_clustering import dataset

from gmldf.automl.base import TrainingFailure
from gmldf.core.config import MLSpec
from gmldf.core.types import ColumnSpec
from gmldf.model_lifecycle import local


def spec(refit=False, metric="silhouette"):
    return MLSpec.model_validate(
        {
            "task": "clustering",
            "features": ["x", "y"],
            "preprocessing": {"numeric": ["x", "y"], "scaler": "standard"},
            "algorithms": [{"name": "sklearn.kmeans", "search_space": {"n_clusters": [2, 3]}}],
            "evaluation": {"metric": metric},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "holdout_internal",
                "validation_fraction": 0.2,
                "seed": 42,
                "row_id_column": "record_id",
                "max_assessment_rows": 100,
            },
            "refit_on_all_data": refit,
        }
    )


def context(tmp_path, **updates):
    return candidate_context().model_copy(
        update={
            "artifact_root": tmp_path.as_uri(),
            "allowed_capabilities": candidate_context().allowed_capabilities
            + [local.LOCAL_SAVE.id],
            "artifact_saver": local.save,
            **updates,
        }
    )


@pytest.mark.parametrize("refit", [False, True])
def test_clustering_publishes_named_assessment_population_and_identity_preserving_assignments(
    tmp_path, refit
):
    from gmldf.automl.clustering_training import ClusteringTrainer

    result = ClusteringTrainer().train(dataset(), spec(refit), context(tmp_path))
    assert result.pipeline.task == "clustering"
    assert result.assessment.protocol == "holdout_internal" and result.assessment.row_count == 20
    assert result.assessment.test_score is None and result.assessment.split_id.startswith("sha256:")
    assert result.assessment.validation_score > 0.9 and result.assessment.greater_is_better
    assert result.evaluated_fit.row_count == 80 and result.assessment_fit_count == 0
    assert result.predictions.row_count == 100
    assert result.predictions.handle["record_id"].to_list() == list(range(100))
    assert result.predictions.handle["cluster"].nunique() == 2
    assert [c.name for c in result.feature_signature] == ["record_id", "x", "y"]
    assert len(result.candidates) == 2 and all(
        c.algorithm == "sklearn.kmeans" for c in result.candidates
    )
    assert result.assessment.validation_score == max(c.validation_score for c in result.candidates)
    assert result.assessment.model == result.evaluated_model and result.model.uri.startswith(
        "file:"
    )
    if refit:
        assert result.refit_model == result.model != result.evaluated_model
        assert result.refit_fit.row_count == 100 and result.refit_fit_count == 1
        assert len(list(tmp_path.glob("*.gmldf.zip"))) == 2
    else:
        assert result.refit_model is None and result.model == result.evaluated_model
        assert len(list(tmp_path.glob("*.gmldf.zip"))) == 1


def test_clustering_external_labels_are_assessment_only(tmp_path):
    from gmldf.automl.clustering_training import ClusteringTrainer

    data = dataset()
    data.handle["truth"] = ["left"] * 50 + ["right"] * 50
    data = data.model_copy(
        update={"columns": [*data.columns, ColumnSpec(name="truth", dtype="string")]}
    )
    values = spec().model_dump()
    values["target"] = "truth"
    values["evaluation"]["metric"] = "adjusted_rand_score"
    values["split"]["method"] = "holdout_external"
    result = ClusteringTrainer().train(data, MLSpec.model_validate(values), context(tmp_path))
    assert (
        result.assessment.protocol == "holdout_external"
        and result.assessment.validation_score == 1.0
    )
    assert "truth" not in [c.name for c in result.feature_signature]
    assert result.assessment.test_score is None


def test_clustering_davies_bouldin_selects_smallest_metric(tmp_path):
    from gmldf.automl.clustering_training import ClusteringTrainer

    result = ClusteringTrainer().train(dataset(), spec(metric="davies_bouldin"), context(tmp_path))
    assert not result.assessment.greater_is_better
    assert result.assessment.validation_score == min(c.validation_score for c in result.candidates)


def test_data_incompatible_cluster_count_fails_only_that_trial_and_counts_no_fit(tmp_path):
    from gmldf.automl.clustering_training import ClusteringTrainer

    values = spec().model_dump()
    values["algorithms"][0]["search_space"]["n_clusters"] = [2, 100]
    result = ClusteringTrainer().train(dataset(), MLSpec.model_validate(values), context(tmp_path))
    assert [c.status for c in result.candidates] == ["succeeded", "failed"]
    assert result.candidates[1].fit_count == 0
    assert result.pipeline.selected_trial_id == result.candidates[0].trial_id


def test_clustering_cancellation_preserves_known_trial_and_no_artifacts(tmp_path):
    from gmldf.automl.clustering_training import ClusteringTrainer

    stopped = False

    def event(record):
        nonlocal stopped
        if record.kind == "trial" and record.event == "succeeded":
            stopped = True

    with pytest.raises(TrainingFailure) as caught:
        ClusteringTrainer().train(
            dataset(), spec(), context(tmp_path, cancelled=lambda: stopped, event_recorder=event)
        )
    assert caught.value.cancelled and len(caught.value.trials) == 1
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


def test_clustering_oversize_assessment_rejects_without_trials_or_artifacts(tmp_path):
    from gmldf.automl.clustering_training import ClusteringTrainer

    values = spec().model_dump()
    values["split"]["max_assessment_rows"] = 10
    with pytest.raises(TrainingFailure) as caught:
        ClusteringTrainer().train(dataset(), MLSpec.model_validate(values), context(tmp_path))
    assert caught.value.error.code == "RESOURCE_LIMIT" and not caught.value.trials
    assert not list(tmp_path.glob("*.gmldf.zip"))
