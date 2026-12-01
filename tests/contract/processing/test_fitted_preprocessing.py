import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity


def dataset(values, categories):
    frame = pd.DataFrame(
        {"x": pd.array(values, dtype="Float64"), "category": pd.array(categories, dtype="string")}
    )
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        columns=[
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="category", dtype="string"),
        ],
        row_count=len(frame),
    ).with_handle(frame)


def context():
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=["pandas_sklearn_preprocess"],
    )


def spec(**changes):
    from gmldf.processing.preprocessing import FeatureSpec

    return FeatureSpec(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        numeric_imputation="mean",
        scaler="standard",
        unknown_categories="ignore",
        **changes,
    )


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def test_fit_is_fold_local_inference_does_not_refit_and_owned_serialization_preserves_signature(
    monkeypatch,
):
    from sklearn.compose import ColumnTransformer

    from gmldf.processing.preprocessing import fit_preprocessor

    train = dataset([1.0, None, 3.0], ["a", "a", "b"])
    original = train.handle.copy(deep=True)
    fitted = fit_preprocessor(train, spec(), context())
    before = dense(fitted.transform(train))
    assert [c.name for c in fitted.feature_signature] == [
        "numeric__x",
        "categorical__category_a",
        "categorical__category_b",
    ]
    np.testing.assert_allclose(before[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    np.testing.assert_allclose(before[:, 1:], [[1, 0], [1, 0], [0, 1]])
    validation = dataset([1000.0], ["validation_only"])
    expected = (1000 - 2) / np.sqrt(2 / 3)

    def forbidden(*args, **kwargs):
        pytest.fail("inference refitted preprocessing")

    monkeypatch.setattr(ColumnTransformer, "fit", forbidden)
    transformed = dense(fitted.transform(validation))
    assert transformed[0, 0] == pytest.approx(expected)
    np.testing.assert_array_equal(transformed[0, 1:], [0, 0])
    np.testing.assert_array_equal(dense(fitted.transform(train)), before)
    restored = pickle.loads(pickle.dumps(fitted))
    assert restored.feature_signature == fitted.feature_signature
    np.testing.assert_array_equal(dense(restored.transform(validation)), transformed)
    pd.testing.assert_frame_equal(train.handle, original)


def test_refit_is_a_distinct_preprocessor_and_variance_selection_is_fold_local():
    from gmldf.processing.preprocessing import fit_preprocessor

    train = dataset([1.0, 3.0], ["a", "a"])
    first = fit_preprocessor(train, spec(selector="variance"), context())
    before = dense(first.transform(train)).copy()
    assert [c.name for c in first.feature_signature] == ["numeric__x"]
    all_data = dataset([1.0, 3.0, 1000.0], ["a", "a", "new"])
    refit = fit_preprocessor(all_data, spec(selector="variance"), context())
    assert refit is not first and len(refit.feature_signature) == 3
    np.testing.assert_array_equal(dense(first.transform(train)), before)
    assert dense(refit.transform(train))[0, 0] != before[0, 0]


@pytest.mark.parametrize("invalid", ["missing_column", "type", "infinite", "all_missing", "policy"])
def test_preprocessing_rejects_incompatible_inputs_and_denied_work(invalid):
    from gmldf.processing.preprocessing import fit_preprocessor

    train = dataset([1.0, 3.0], ["a", "b"])
    ctx = context()
    if invalid == "missing_column":
        train = train.with_handle(train.handle.drop(columns="x"))
    elif invalid == "type":
        train = train.model_copy(
            update={"columns": [ColumnSpec(name="x", dtype="string"), train.columns[1]]}
        )
    elif invalid == "infinite":
        train.handle.loc[0, "x"] = float("inf")
    elif invalid == "all_missing":
        train.handle["x"] = pd.Series([pd.NA, pd.NA], dtype="Float64")
    else:
        ctx = ctx.model_copy(update={"allowed_capabilities": []})
    with pytest.raises(FrameworkError) as caught:
        fit_preprocessor(train, spec(), ctx)
    assert caught.value.error.code == ("POLICY_DENIED" if invalid == "policy" else "DATA_INVALID")


def test_preprocessing_module_import_does_not_load_its_optional_dependencies():
    code = "import gmldf.processing.preprocessing,sys; assert not any(n.split('.')[0] in {'sklearn','numpy','pandas','scipy'} for n in sys.modules)"
    response = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr


@pytest.mark.parametrize(
    "changes",
    [
        {"features": ["x", "x"], "numeric": ["x"], "categorical": []},
        {"features": ["x"], "numeric": ["x"], "categorical": ["x"]},
        {"features": ["x"], "numeric": [], "categorical": []},
        {"features": ["x"], "numeric": ["x"], "scaler": "custom.import"},
    ],
)
def test_preprocessing_intent_has_explicit_disjoint_complete_feature_roles(changes):
    from pydantic import ValidationError

    from gmldf.processing.preprocessing import FeatureSpec

    with pytest.raises(ValidationError):
        FeatureSpec(**changes)


def test_configured_categorical_imputation_and_unknown_error_are_reused_without_refit():
    from gmldf.processing.preprocessing import FeatureSpec, fit_preprocessor

    values = dict(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        numeric_imputation="median",
        categorical_imputation="most_frequent",
        unknown_categories="error",
    )
    train = dataset([1.0, None, 3.0], [None, "a", "b"])
    fitted = fit_preprocessor(train, FeatureSpec(**values), context())
    np.testing.assert_array_equal(dense(fitted.transform(train)), [[1, 1, 0], [2, 1, 0], [3, 0, 1]])
    with pytest.raises(FrameworkError) as caught:
        fitted.transform(dataset([10.0], ["SENTINEL_UNKNOWN_CATEGORY"]))
    assert "SENTINEL" not in str(caught.value)
    assert "SENTINEL" not in caught.value.error.model_dump_json()


def test_numeric_passthrough_keeps_explicit_signature_and_returns_finite_features():
    from gmldf.processing.preprocessing import FeatureSpec, fit_preprocessor

    train = dataset([1.0, 3.0], ["ignored", "ignored"])
    fitted = fit_preprocessor(train, FeatureSpec(features=["x"], numeric=["x"]), context())
    assert [column.name for column in fitted.feature_signature] == ["numeric__x"]
    np.testing.assert_array_equal(dense(fitted.transform(train)), [[1.0], [3.0]])
    empty = dataset([], [])
    assert fitted.transform(empty).shape == (0, 1)


def test_declared_integer_features_cannot_hide_fractional_native_values():
    from gmldf.processing.preprocessing import FeatureSpec, fit_preprocessor

    train = dataset([1.5, 3.0], ["a", "b"])
    train = train.model_copy(
        update={"columns": [ColumnSpec(name="x", dtype="int64"), train.columns[1]]}
    )
    with pytest.raises(FrameworkError):
        fit_preprocessor(train, FeatureSpec(features=["x"], numeric=["x"]), context())
