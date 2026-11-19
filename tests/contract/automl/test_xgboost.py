import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.preprocessing import PREPROCESS, FeatureSpec


def source(task, integer_labels=False):
    x = np.linspace(-2, 2, 120)
    target = (
        3 * x - 2
        if task == "regression"
        else ([10] * 60 + [30] * 60 if integer_labels else ["no"] * 60 + ["yes"] * 60)
    )
    frame = pd.DataFrame({"x": x, "category": ["a", "b"] * 60, "target": target})
    dtype = "float64" if task == "regression" else "int64" if integer_labels else "string"
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=120,
        columns=[
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="category", dtype="string"),
            ColumnSpec(name="target", dtype=dtype),
        ],
    ).with_handle(frame)


def features():
    return FeatureSpec(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        scaler="standard",
        unknown_categories="ignore",
    )


def context():
    from gmldf.automl.candidates.xgboost import CAPABILITIES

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


@pytest.mark.parametrize(
    "task,algorithm",
    [("classification", "xgboost.classifier"), ("regression", "xgboost.regressor")],
)
def test_native_cpu_xgboost_fits_supplied_rows_and_roundtrips_without_fit(
    task, algorithm, monkeypatch
):
    from sklearn.pipeline import Pipeline

    from gmldf.automl.candidates.xgboost import fit_xgboost, native_xgboost

    sdk = native_xgboost()
    data = source(task)
    before = data.handle.copy(deep=True)
    model = fit_xgboost(
        data,
        task=task,
        algorithm=algorithm,
        target="target",
        features=features(),
        parameters={"n_estimators": 30},
        seed=42,
        context=context(),
    )
    assert model.fit_rows == 120 and model.task == task and model.algorithm == algorithm
    assert model.preprocessing.input_signature == tuple(data.columns[:2])
    assert model._booster.num_boosted_rounds() == 30
    predicted = model.predict(data)
    if task == "classification":
        assert (
            model.classes == ("no", "yes") and (predicted == data.handle["target"]).mean() >= 0.95
        )
        assert model.predict_proba(data).shape == (120, 2)
        assert np.allclose(model.predict_proba(data).sum(axis=1), 1.0)
    else:
        assert (
            np.isfinite(predicted).all() and np.mean((predicted - data.handle["target"]) ** 2) < 0.5
        )
    restored = pickle.loads(pickle.dumps(model, protocol=5))

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(sdk, "train", forbidden)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    assert np.array_equal(restored.predict(data), predicted)
    changed = data.handle.copy(deep=True)
    changed["category"] = "unseen"
    assert restored.predict(data.with_handle(changed)).shape == (120,)
    pd.testing.assert_frame_equal(data.handle, before)


def test_xgboost_classifier_preserves_nonzero_integer_labels_and_multiclass_order():
    from gmldf.automl.candidates.xgboost import fit_xgboost

    data = source("classification", integer_labels=True)
    model = fit_xgboost(
        data,
        task="classification",
        algorithm="xgboost.classifier",
        target="target",
        features=features(),
        parameters={"n_estimators": 30},
        seed=42,
        context=context(),
    )
    assert model.classes == (10, 30) and set(model.predict(data)) == {10, 30}
    data.handle["target"] = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 40)
    data = data.model_copy(
        update={"columns": [*data.columns[:2], ColumnSpec(name="target", dtype="string")]}
    )
    model = fit_xgboost(
        data,
        task="classification",
        algorithm="xgboost.classifier",
        target="target",
        features=features(),
        parameters={"n_estimators": 50},
        seed=42,
        context=context(),
    )
    assert model.classes == ("a", "b", "c") and model.predict_proba(data).shape == (120, 3)
    assert (model.predict(data) == data.handle["target"]).mean() >= 0.95
    assert np.allclose(model.predict_proba(data).sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_estimators": 0},
        {"max_depth": 0},
        {"learning_rate": float("nan")},
        {"subsample": 0.0},
        {"device": "cuda"},
        {"tree_method": "gpu_hist"},
        {"nthread": 8},
    ],
)
def test_xgboost_invalid_or_unverified_settings_reject_before_native_fit(parameters, monkeypatch):
    from gmldf.automl.candidates.xgboost import fit_xgboost, native_xgboost

    sdk = native_xgboost()

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_parameter_validation")

    monkeypatch.setattr(sdk, "train", forbidden)
    with pytest.raises(ConfigError):
        fit_xgboost(
            source("regression"),
            task="regression",
            algorithm="xgboost.regressor",
            target="target",
            features=features(),
            parameters=parameters,
            seed=42,
            context=context(),
        )


def test_xgboost_task_and_policy_mismatch_reject_before_fit():
    from gmldf.automl.candidates.xgboost import fit_xgboost

    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        fit_xgboost(
            source("regression"),
            task="regression",
            algorithm="xgboost.classifier",
            target="target",
            features=features(),
            parameters={},
            seed=42,
            context=context(),
        )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        fit_xgboost(
            source("regression"),
            task="regression",
            algorithm="xgboost.regressor",
            target="target",
            features=features(),
            parameters={},
            seed=42,
            context=context().model_copy(update={"allowed_capabilities": []}),
        )


def test_missing_native_xgboost_runtime_is_a_safe_capability_error(monkeypatch):
    from gmldf.automl.candidates import xgboost as module

    def unavailable(*args):
        raise OSError("SECRET native linker detail")

    monkeypatch.setattr(module, "import_module", unavailable)
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED") as caught:
        module.native_xgboost()
    assert caught.value.error.path == "dependencies.xgboost_native"
    assert "SECRET" not in caught.value.error.model_dump_json()


def test_xgboost_provider_module_import_is_lazy():
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'xgboost','sklearn','numpy','pandas','pyarrow'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,Block())
from gmldf.automl.candidates.xgboost import CAPABILITIES
assert len(CAPABILITIES)==2
assert not any(name.split('.')[0] in {'xgboost','sklearn','numpy','pandas','pyarrow'} for name in sys.modules)
"""
    response = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr


def training_spec(task, refit=False):
    from gmldf.core.config import MLSpec

    return MLSpec.model_validate(
        {
            "task": task,
            "features": ["x", "category"],
            "target": "target",
            "preprocessing": {
                "numeric": ["x"],
                "categorical": ["category"],
                "scaler": "standard",
                "unknown_categories": "ignore",
            },
            "algorithms": [
                {
                    "name": "xgboost.classifier"
                    if task == "classification"
                    else "xgboost.regressor",
                    "parameters": {"n_estimators": 20, "max_depth": 3},
                    "search_space": {"learning_rate": [0.1, 0.2]},
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "split": {
                "method": "stratified_holdout" if task == "classification" else "random_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "refit_on_all_data": refit,
        }
    )


def training_context(tmp_path, **updates):
    from gmldf.model_lifecycle import local

    return context().model_copy(
        update={
            "artifact_root": tmp_path.as_uri(),
            "artifact_saver": local.save,
            "allowed_capabilities": [*context().allowed_capabilities, local.LOCAL_SAVE.id],
            **updates,
        }
    )


def trainer(task):
    from gmldf.automl.classification_training import ClassificationTrainer
    from gmldf.automl.regression_training import RegressionTrainer

    return ClassificationTrainer() if task == "classification" else RegressionTrainer()


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("refit", [False, True])
def test_configured_xgboost_search_uses_shared_budget_assessment_and_distinct_refit(
    tmp_path, task, refit
):
    from gmldf.automl.candidates.xgboost import DEPENDENCIES
    from gmldf.automl.default_spaces import resolve_search

    spec = training_spec(task, refit)
    (domain,) = resolve_search(spec)
    assert domain.algorithm == spec.algorithms[0].name
    assert domain.defaults_version == domain.algorithm + ".v1"
    assert domain.domain["learning_rate"] == [0.1, 0.2]
    result = trainer(task).train(source(task), spec, training_context(tmp_path))
    assert len(result.candidates) == 2
    assert all(
        r.algorithm == domain.algorithm and r.status == "succeeded" and r.fit_count == 1
        for r in result.candidates
    )
    assert result.evaluated_fit.row_count == 96 and result.predictions.row_count == 24
    assert result.assessment_fit_count == 1
    variant = "classifier" if task == "classification" else "regressor"
    assert result.pipeline.format == f"gmldf.xgboost.{variant}.pickle.v1"
    assert all(result.pipeline.dependencies[k] == v for k, v in DEPENDENCIES.items())
    native = pickle.loads(result.pipeline.content)
    assert native.seed == 42 and native.fit_rows == (120 if refit else 96)
    assert native.preprocessing.input_signature == tuple(source(task).columns[:2])
    choose = max if task == "classification" else min
    assert result.assessment.validation_score == choose(
        r.validation_score for r in result.candidates
    )
    assert (
        result.assessment.test_score >= 0.9
        if task == "classification"
        else result.assessment.test_score < 0.7
    )
    assert len(list(tmp_path.glob("*.gmldf.zip"))) == (2 if refit else 1)
    if refit:
        assert result.refit_model == result.model != result.evaluated_model
        assert result.refit_fit.row_count == 120


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_xgboost_cancellation_keeps_one_trial_without_artifacts(tmp_path, task):
    from gmldf.automl.base import TrainingFailure

    stopped = False

    def record(event):
        nonlocal stopped
        if event.kind == "trial" and event.event == "succeeded":
            stopped = True

    with pytest.raises(TrainingFailure) as caught:
        trainer(task).train(
            source(task),
            training_spec(task),
            training_context(tmp_path, cancelled=lambda: stopped, event_recorder=record),
        )
    assert caught.value.cancelled and len(caught.value.trials) == 1
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_xgboost_native_runtime_is_validated_before_data_access(task, monkeypatch):
    from gmldf.automl import supervised_training as module

    def unavailable():
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dependencies.xgboost_native")

    monkeypatch.setattr(module, "native_xgboost", unavailable)
    with pytest.raises(FrameworkError) as caught:
        trainer(task).validate(training_spec(task), context())
    assert caught.value.error.path == "dependencies.xgboost_native"
