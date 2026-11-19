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
