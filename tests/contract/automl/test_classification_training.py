from dataclasses import replace

import pytest
from test_sklearn_classification import context as candidate_context
from test_sklearn_classification import dataset

from gmldf.automl.base import TrainingFailure
from gmldf.core.config import MLSpec
from gmldf.model_lifecycle import local


def spec(refit=False):
    return MLSpec.model_validate(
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
            "algorithms": [
                {"name": "sklearn.dummy_classifier"},
                {"name": "sklearn.logistic_regression", "search_space": {"C": [0.1, 1.0]}},
            ],
            "evaluation": {"metric": "accuracy"},
            "tuning": {"max_trials": 3, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "stratified_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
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
def test_budgeted_selection_assessment_and_optional_refit_publish_core_results(tmp_path, refit):
    from gmldf.automl.classification_training import ClassificationTrainer

    result = ClassificationTrainer().train(dataset(), spec(refit), context(tmp_path))
    assert result.pipeline.task == "classification"
    assert result.assessment.greater_is_better and result.assessment.test_score >= 0.9
    assert result.evaluated_fit.row_count == 80 and result.predictions.row_count == 20
    assert result.assessment_fit_count == 1 and len(result.candidates) == 3
    assert [record.algorithm for record in result.candidates] == [
        "sklearn.dummy_classifier",
        "sklearn.logistic_regression",
        "sklearn.logistic_regression",
    ]
    assert all(
        record.status == "succeeded" and record.fit_count == 1 for record in result.candidates
    )
    assert result.assessment.validation_score == max(
        record.validation_score for record in result.candidates
    )
    assert (
        result.model.uri.startswith("file:") and result.assessment.model == result.evaluated_model
    )
    assert result.feature_signature == [
        column for column in dataset().columns if column.name in {"x", "category"}
    ]
    if refit:
        assert result.refit_model == result.model != result.evaluated_model
        assert result.refit_fit.row_count == 100 and result.refit_fit_count == 1
        assert len(list(tmp_path.glob("*.gmldf.zip"))) == 2
    else:
        assert result.model == result.evaluated_model and result.refit_fit is None
        assert len(list(tmp_path.glob("*.gmldf.zip"))) == 1


def test_test_label_mutation_cannot_change_validation_selection(tmp_path, monkeypatch):
    from gmldf.automl import classification_training as module
    from gmldf.automl.classification import split_classification_data

    data = dataset()
    split = split_classification_data(data, spec())
    monkeypatch.setattr(module, "split_classification_data", lambda *args: split)
    first = module.ClassificationTrainer().train(data, spec(), context(tmp_path / "first"))
    changed = split.test.handle.copy(deep=True)
    changed["label"] = changed["label"].map({"yes": "no", "no": "yes"})
    altered = replace(split, test=split.test.with_handle(changed))
    monkeypatch.setattr(module, "split_classification_data", lambda *args: altered)
    second = module.ClassificationTrainer().train(data, spec(), context(tmp_path / "second"))
    assert [(r.algorithm, r.parameters, r.validation_score) for r in first.candidates] == [
        (r.algorithm, r.parameters, r.validation_score) for r in second.candidates
    ]
    assert first.pipeline.selected_trial_id == second.pipeline.selected_trial_id
    assert first.assessment.test_score != second.assessment.test_score


def test_cancellation_preserves_known_trials_and_publishes_nothing(tmp_path):
    from gmldf.automl.classification_training import ClassificationTrainer

    events = []
    stopped = False

    def record(event):
        nonlocal stopped
        events.append(event)
        if event.kind == "trial" and event.event == "succeeded":
            stopped = True

    with pytest.raises(TrainingFailure) as caught:
        ClassificationTrainer().train(
            dataset(), spec(), context(tmp_path, cancelled=lambda: stopped, event_recorder=record)
        )
    assert caught.value.cancelled and caught.value.completed is None
    assert len(caught.value.trials) == 1 and caught.value.trials[0].status == "succeeded"
    assert not list(tmp_path.glob("*.gmldf.zip"))


def test_nonconvergence_is_a_failed_trial_and_only_listed_baseline_can_win(tmp_path):
    from gmldf.automl.classification_training import ClassificationTrainer

    values = spec().model_dump()
    values["algorithms"] = [
        {
            "name": "sklearn.logistic_regression",
            "parameters": {"max_iter": 1},
            "search_space": {"C": [1.0], "tol": [1e-12]},
        },
        {"name": "sklearn.dummy_classifier"},
    ]
    values["tuning"]["max_trials"] = 2
    result = ClassificationTrainer().train(
        dataset(), MLSpec.model_validate(values), context(tmp_path)
    )
    assert [r.status for r in result.candidates] == ["failed", "succeeded"]
    assert result.candidates[1].trial_id == result.pipeline.selected_trial_id


def test_all_failed_candidates_report_trials_without_artifacts(tmp_path):
    from gmldf.automl.classification_training import ClassificationTrainer

    values = spec().model_dump()
    values["algorithms"] = [
        {
            "name": "sklearn.logistic_regression",
            "parameters": {"max_iter": 1},
            "search_space": {"C": [1.0], "tol": [1e-12]},
        }
    ]
    with pytest.raises(TrainingFailure) as caught:
        ClassificationTrainer().train(dataset(), MLSpec.model_validate(values), context(tmp_path))
    assert not caught.value.cancelled and caught.value.completed is None
    assert len(caught.value.trials) == 1 and caught.value.trials[0].status == "failed"
    assert not list(tmp_path.glob("*.gmldf.zip"))
