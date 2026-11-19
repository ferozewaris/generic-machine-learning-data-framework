from dataclasses import replace

import pytest
from test_sklearn_regression import context as candidate_context
from test_sklearn_regression import dataset

from gmldf.automl.base import TrainingFailure
from gmldf.core.config import MLSpec
from gmldf.model_lifecycle import local


def spec(refit=False, metric="mae"):
    return MLSpec.model_validate(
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
            "algorithms": [
                {"name": "sklearn.dummy_regressor"},
                {"name": "sklearn.ridge", "search_space": {"alpha": [0.1, 1.0]}},
            ],
            "evaluation": {"metric": metric},
            "tuning": {"max_trials": 3, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "random_holdout",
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
def test_regression_trials_assessment_and_optional_refit_use_shared_core_contracts(tmp_path, refit):
    from gmldf.automl.regression_training import RegressionTrainer

    result = RegressionTrainer().train(dataset(), spec(refit), context(tmp_path))
    assert result.pipeline.task == "regression" and result.pipeline.class_labels == []
    assert not result.assessment.greater_is_better and result.assessment.test_score < 0.1
    assert result.assessment.validation_score == min(r.validation_score for r in result.candidates)
    assert result.evaluated_fit.row_count == 80 and result.predictions.row_count == 20
    assert [r.algorithm for r in result.candidates] == [
        "sklearn.dummy_regressor",
        "sklearn.ridge",
        "sklearn.ridge",
    ]
    assert all(r.status == "succeeded" and r.fit_count == 1 for r in result.candidates)
    assert result.predictions.columns[0].dtype == "float64"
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


def test_regression_test_target_mutation_cannot_change_validation_ranking(tmp_path, monkeypatch):
    from gmldf.automl import regression_training as module
    from gmldf.automl.regression import split_regression_data

    data = dataset()
    split = split_regression_data(data, spec())
    monkeypatch.setattr(module, "split_regression_data", lambda *args: split)
    first = module.RegressionTrainer().train(data, spec(), context(tmp_path / "first"))
    changed = split.test.handle.copy(deep=True)
    changed["target"] = -changed["target"] * 100
    altered = replace(split, test=split.test.with_handle(changed))
    monkeypatch.setattr(module, "split_regression_data", lambda *args: altered)
    second = module.RegressionTrainer().train(data, spec(), context(tmp_path / "second"))
    assert [(r.algorithm, r.parameters, r.validation_score) for r in first.candidates] == [
        (r.algorithm, r.parameters, r.validation_score) for r in second.candidates
    ]
    assert first.pipeline.selected_trial_id == second.pipeline.selected_trial_id
    assert first.assessment.test_score != second.assessment.test_score


def test_regression_cancellation_keeps_known_trial_evidence_without_publication(tmp_path):
    from gmldf.automl.regression_training import RegressionTrainer

    stopped = False

    def event(record):
        nonlocal stopped
        if record.kind == "trial" and record.event == "succeeded":
            stopped = True

    with pytest.raises(TrainingFailure) as caught:
        RegressionTrainer().train(
            dataset(), spec(), context(tmp_path, cancelled=lambda: stopped, event_recorder=event)
        )
    assert caught.value.cancelled and len(caught.value.trials) == 1
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


def test_regression_r2_selects_the_greatest_validation_score(tmp_path):
    from gmldf.automl.regression_training import RegressionTrainer

    result = RegressionTrainer().train(dataset(), spec(metric="r2"), context(tmp_path))
    assert result.assessment.greater_is_better
    assert result.assessment.validation_score == max(r.validation_score for r in result.candidates)
    assert result.assessment.test_score > 0.99
