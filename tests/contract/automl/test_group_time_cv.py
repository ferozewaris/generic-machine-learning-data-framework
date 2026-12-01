import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef


def dataset(task="regression"):
    x = np.linspace(-2, 2, 120)
    frame = pd.DataFrame(
        {
            "x": x,
            "entity": np.repeat(np.arange(20), 6),
            "time": pd.date_range("2024-01-01", periods=60, tz="UTC").repeat(2),
            "target": ["no", "yes"] * 60 if task == "classification" else 3 * x - 2,
        }
    )
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=120,
        source_version="v1",
        columns=[
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="entity", dtype="int64"),
            ColumnSpec(name="time", dtype="timestamp"),
            ColumnSpec(name="target", dtype="string" if task == "classification" else "float64"),
        ],
    ).with_handle(frame)


def spec(protocol="group_kfold", task="regression"):
    split = {"method": protocol, "n_splits": 3}
    if protocol == "group_kfold":
        split.update(test_fraction=0.2, seed=42)
    else:
        split.update(
            validation_steps=5,
            gap_steps=2,
            test_start="2024-02-20T00:00:00Z",
            test_end="2024-02-29T00:00:00Z",
        )
    return MLSpec.model_validate(
        {
            "task": task,
            "features": ["x"],
            "target": "target",
            "preprocessing": {"numeric": ["x"], "scaler": "standard"},
            "group_columns": ["entity"] if protocol == "group_kfold" else [],
            "time_column": "time" if protocol == "temporal_cv" else None,
            "algorithms": [
                {
                    "name": "sklearn.logistic_regression"
                    if task == "classification"
                    else "sklearn.ridge"
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": split,
        }
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_group_cv_preserves_entities_and_keeps_test_out_of_every_fold(task):
    from gmldf.automl.splits import split_cv_data

    result = split_cv_data(dataset(task), spec(task=task))
    assert (
        len(result.folds) == 3
        and result.development.row_count == 96
        and result.test.row_count == 24
    )
    test_entities = set(result.test.handle.entity)
    seen = []
    for fold in result.folds:
        train, validation = fold.train.handle, fold.validation.handle
        assert set(train.entity).isdisjoint(validation.entity)
        assert test_entities.isdisjoint(train.entity) and test_entities.isdisjoint(
            validation.entity
        )
        seen.extend(validation.x.to_list())
    assert sorted(seen) == sorted(result.development.handle.x.to_list())
    assert result.split_id == split_cv_data(dataset(task), spec(task=task)).split_id


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_temporal_cv_respects_shared_timestamp_blocks_expanding_history_and_explicit_gaps(task):
    from gmldf.automl.splits import split_cv_data

    result = split_cv_data(dataset(task), spec("temporal_cv", task))
    assert len(result.folds) == 3 and result.test.row_count == 20
    assert (
        result.development.handle.time.max() + pd.Timedelta(days=2) < result.test.handle.time.min()
    )
    sizes = []
    for fold in result.folds:
        train, validation = fold.train.handle, fold.validation.handle
        assert train.time.max() + pd.Timedelta(days=2) < validation.time.min()
        assert validation.time.max() < result.test.handle.time.min()
        assert set(train.time).isdisjoint(validation.time)
        assert validation.time.nunique() == 5
        sizes.append(len(train))
    assert sizes == sorted(set(sizes))


@pytest.mark.parametrize("change", ["null_group", "few_groups", "naive_time", "large_gap"])
def test_invalid_group_time_populations_reject_before_any_candidate_fit(change):
    from gmldf.automl.splits import split_cv_data

    data = dataset()
    values = spec().model_dump()
    if change == "null_group":
        data.handle["entity"] = data.handle.entity.astype("Int64")
        data.handle.loc[0, "entity"] = pd.NA
    elif change == "few_groups":
        data.handle["entity"] %= 3
    else:
        values = spec("temporal_cv").model_dump()
        if change == "naive_time":
            data.handle["time"] = data.handle.time.dt.tz_localize(None)
        else:
            values["split"]["gap_steps"] = 100
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_cv_data(data, MLSpec.model_validate(values))


def context(root, task):
    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.core.types import RunContext, RunIdentity
    from gmldf.model_lifecycle import local

    trainer = ClassificationTrainer if task == "classification" else RegressionTrainer
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=root.as_uri(),
        trusted_artifact_roots=[root.as_uri()],
        artifact_saver=local.save,
        allowed_capabilities=[c.id for c in trainer.capabilities]
        + [c.id for c in local.capabilities]
        + ["local_pickle_load"],
    )


@pytest.mark.parametrize("protocol", ["group_kfold", "temporal_cv"])
@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("refit", [False, True])
def test_cv_training_accounts_fold_fits_and_reloads_distinct_evaluated_refit_artifacts(
    tmp_path, protocol, task, refit, monkeypatch
):
    from sklearn.pipeline import Pipeline

    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.model_lifecycle import local

    data = dataset(task)
    values = spec(protocol, task).model_dump()
    values["refit_on_all_data"] = refit
    training_spec = MLSpec.model_validate(values)
    trainer = ClassificationTrainer() if task == "classification" else RegressionTrainer()
    ctx = context(tmp_path, task)
    result = trainer.train(data, training_spec, ctx)
    assert len(result.candidates) == 2 and all(
        c.status == "succeeded" and c.fit_count == 3 for c in result.candidates
    )
    for candidate in result.candidates:
        assert len(candidate.fold_scores) == 3
        assert candidate.validation_score == pytest.approx(
            np.mean([f.score for f in candidate.fold_scores])
        )
        assert all(f.train_rows > 0 and f.validation_rows > 0 for f in candidate.fold_scores)
        if protocol == "temporal_cv":
            assert all(
                f.train_cutoff < f.validation_start <= f.validation_end
                for f in candidate.fold_scores
            )
    assert result.evaluated_fit.row_count == 96 and result.assessment_fit_count == 1
    assert (
        result.assessment.protocol == protocol
        and result.assessment.row_count == result.predictions.row_count
    )
    assert result.evaluated_fit.cutoff == (
        pd.Timestamp("2024-02-17", tz="UTC") if protocol == "temporal_cv" else None
    )
    if refit:
        assert result.refit_fit.row_count == 120 and result.refit_fit_count == 1
        assert result.model == result.refit_model != result.evaluated_model
        assert result.refit_fit.cutoff == (
            pd.Timestamp("2024-02-29", tz="UTC") if protocol == "temporal_cv" else None
        )
    assert len(list(tmp_path.glob("*.gmldf.zip"))) == (2 if refit else 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    loaded = local.load(result.model, ctx)
    inputs = DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(pd.DataFrame({"x": [-1.0, 0.0, 1.0]}))
    assert loaded.predict(inputs).predictions.row_count == 3


@pytest.mark.parametrize("protocol", ["group_kfold", "temporal_cv"])
@pytest.mark.parametrize("metric", ["r2", "mape"])
def test_invalid_test_metric_population_rejects_before_any_fold_fit(protocol, metric):
    from gmldf.automl.splits import split_cv_data

    data, values = dataset(), spec(protocol).model_dump()
    test = split_cv_data(data, MLSpec.model_validate(values)).test.handle.index
    data.handle.loc[test, "target"] = 0.0
    values["evaluation"]["metric"] = metric
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_cv_data(data, MLSpec.model_validate(values))


@pytest.mark.parametrize("protocol", ["group_kfold", "temporal_cv"])
def test_cv_scores_match_independently_fitted_fold_preprocessing(tmp_path, protocol):
    from gmldf.automl.candidates.sklearn_regression import fit_regressor
    from gmldf.automl.regression import regression_features, regression_score
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.automl.splits import split_cv_data

    data, training_spec = dataset(), spec(protocol)
    training_spec = training_spec.model_copy(
        update={"preprocessing": {**training_spec.preprocessing, "numeric_imputation": "mean"}}
    )
    data.handle.loc[::7, "x"] = np.nan
    ctx = context(tmp_path, "regression")
    result = RegressionTrainer().train(data, training_spec, ctx)
    split = split_cv_data(data, training_spec)
    for candidate in result.candidates:
        expected = []
        for fold in split.folds:
            fitted = fit_regressor(
                fold.train,
                target="target",
                features=regression_features(training_spec),
                algorithm=candidate.algorithm,
                parameters=candidate.parameters,
                context=ctx,
            )
            expected.append(
                regression_score(
                    fold.validation.handle.target, fitted.predict(fold.validation), metric="mae"
                )
            )
        assert [f.score for f in candidate.fold_scores] == pytest.approx(expected)


@pytest.mark.parametrize("protocol", ["group_kfold", "temporal_cv"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cv_test_targets_cannot_affect_candidate_selection(tmp_path, protocol, task):
    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.automl.splits import split_cv_data

    data, training_spec = dataset(task), spec(protocol, task)
    if task == "classification":
        data.handle["x"] = [-1.0, 1.0] * 60
    trainer = ClassificationTrainer() if task == "classification" else RegressionTrainer()
    first = trainer.train(data, training_spec, context(tmp_path / "first", task))
    test_indices = split_cv_data(data, training_spec).test.handle.index
    targets = data.handle.loc[test_indices, "target"]
    data.handle.loc[test_indices, "target"] = (
        targets.map({"no": "yes", "yes": "no"}) if task == "classification" else targets * -100
    )
    second = trainer.train(data, training_spec, context(tmp_path / "second", task))
    assert [(c.parameters, c.validation_score, c.fold_scores) for c in first.candidates] == [
        (c.parameters, c.validation_score, c.fold_scores) for c in second.candidates
    ]
    assert first.pipeline.selected_trial_id == second.pipeline.selected_trial_id
    assert first.assessment.test_score != second.assessment.test_score


def test_cv_cancellation_preserves_completed_fold_evidence_without_publishing(tmp_path):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.regression_training import RegressionTrainer

    stopped = False

    def event(record):
        nonlocal stopped
        if record.kind == "trial" and record.event == "succeeded":
            stopped = True

    ctx = context(tmp_path, "regression").model_copy(
        update={"cancelled": lambda: stopped, "event_recorder": event}
    )
    with pytest.raises(TrainingFailure) as caught:
        RegressionTrainer().train(dataset(), spec(), ctx)
    assert caught.value.cancelled and len(caught.value.trials) == 1
    trial = caught.value.trials[0]
    assert trial.fit_count == 3 and len(trial.fold_scores) == 3
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


def test_cv_failed_first_fold_counts_attempt_and_does_not_add_hidden_baseline(tmp_path):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.classification_training import ClassificationTrainer

    data, values = dataset("classification"), spec(task="classification").model_dump()
    data.handle["x"] = [-1.0, 1.0] * 60
    values["algorithms"] = [
        {
            "name": "sklearn.logistic_regression",
            "parameters": {"max_iter": 1},
            "search_space": {"C": [1.0], "tol": [1e-12]},
        }
    ]
    values["tuning"]["max_trials"] = 1
    with pytest.raises(TrainingFailure) as caught:
        ClassificationTrainer().train(
            data, MLSpec.model_validate(values), context(tmp_path, "classification")
        )
    assert len(caught.value.trials) == 1
    failed = caught.value.trials[0]
    assert failed.status == "failed" and failed.fit_count == 1 and failed.fold_scores == []
    assert failed.error.path == "ml.fit" and failed.error.code == "EXECUTION_FAILED"
    assert not list(tmp_path.glob("*.gmldf.zip"))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_temporal_cv_xgboost_preserves_cutoff_in_trusted_refit_bundle(tmp_path, task):
    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer
    from gmldf.model_lifecycle import local

    data, values = dataset(task), spec("temporal_cv", task).model_dump()
    values["algorithms"] = [
        {
            "name": "xgboost.classifier" if task == "classification" else "xgboost.regressor",
            "parameters": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2},
        }
    ]
    values["tuning"]["max_trials"] = 1
    values["refit_on_all_data"] = True
    trainer = ClassificationTrainer() if task == "classification" else RegressionTrainer()
    ctx = context(tmp_path, task)
    result = trainer.train(data, MLSpec.model_validate(values), ctx)
    assert result.candidates[0].fit_count == 3 and len(result.candidates[0].fold_scores) == 3
    loaded = local.load(result.model, ctx)
    assert loaded.fit.cutoff == result.refit_fit.cutoff == pd.Timestamp("2024-02-29", tz="UTC")
    inputs = DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(data.handle[["x"]].iloc[:3].copy())
    assert loaded.predict(inputs).predictions.row_count == 3
