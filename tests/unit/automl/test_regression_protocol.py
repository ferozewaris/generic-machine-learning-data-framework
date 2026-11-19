import numpy as np
import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef


def spec(**updates):
    values = {
        "task": "regression",
        "target": "target",
        "features": ["x"],
        "preprocessing": {"numeric": ["x"]},
        "algorithms": [{"name": "sklearn.ridge"}],
        "evaluation": {"metric": "mae"},
        "tuning": {"max_trials": 3, "timeout_seconds": 30.0},
        "split": {
            "method": "random_holdout",
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "seed": 42,
        },
    }
    values.update(updates)
    return MLSpec.model_validate(values)


def source():
    return DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=100,
        columns=[ColumnSpec(name="x", dtype="float64"), ColumnSpec(name="target", dtype="float64")],
    ).with_handle(
        pd.DataFrame(
            {"x": np.arange(100, dtype=float), "target": np.arange(100, dtype=float) * 2 + 1}
        )
    )


def test_regression_holdout_uses_disjoint_reproducible_positions_independent_of_targets():
    from gmldf.automl.regression import split_regression_data

    data = source()
    split = split_regression_data(data, spec())
    before = data.handle.copy(deep=True)
    parts = [split.train, split.validation, split.test]
    rows = [set(part.handle["x"]) for part in parts]
    assert [part.row_count for part in parts] == [60, 20, 20]
    assert set.union(*rows) == set(range(100))
    assert not rows[0] & rows[1] and not rows[0] & rows[2] and not rows[1] & rows[2]
    data.handle["target"] = -data.handle["target"] * 100
    again = split_regression_data(data, spec())
    assert split.split_id == again.split_id
    assert [part.handle["x"].to_list() for part in parts] == [
        part.handle["x"].to_list() for part in [again.train, again.validation, again.test]
    ]
    assert (
        split.train.handle["target"].to_list()
        == before.loc[split.train.handle.index, "target"].to_list()
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"task": "classification"},
        {"target": None},
        {"features": []},
        {"features": ["target"]},
        {"algorithms": [{"name": "sklearn.logistic_regression"}]},
        {"evaluation": {"metric": "accuracy"}},
        {"evaluation": {"metric": "mae", "greater_is_better": True}},
        {
            "split": {
                "method": "random_holdout",
                "validation_fraction": 0.8,
                "test_fraction": 0.4,
                "seed": 42,
            }
        },
    ],
)
def test_regression_requires_explicit_compatible_intent(updates):
    from gmldf.automl.regression import validate_regression_spec

    with pytest.raises((ConfigError, FrameworkError)):
        validate_regression_spec(spec(**updates))


@pytest.mark.parametrize("bad", [np.nan, np.inf, "text", True])
def test_regression_rejects_nonfinite_or_non_numeric_targets(bad):
    from gmldf.automl.regression import split_regression_data

    data = source()
    data.handle["target"] = pd.Series([bad] + [1.0] * 99, dtype=object)
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_regression_data(data, spec())


@pytest.mark.parametrize(
    "metric,expected", [("mae", 1.0), ("mse", 1.0), ("rmse", 1.0), ("r2", 0.0), ("mape", 2 / 3)]
)
def test_regression_metrics_are_finite_and_use_explicit_direction(metric, expected):
    from gmldf.automl.regression import regression_score

    assert regression_score([1.0, 3.0], [2.0, 2.0], metric=metric) == pytest.approx(expected)


@pytest.mark.parametrize(
    "actual,predicted,metric",
    [
        ([1.0], [float("nan")], "mae"),
        ([1.0], [float("inf")], "mse"),
        ([0.0], [1.0], "mape"),
        ([1.0, 1.0], [1.0, 2.0], "r2"),
        ([1.0], [1.0, 2.0], "mae"),
    ],
)
def test_invalid_regression_assessment_rejects_explicitly(actual, predicted, metric):
    from gmldf.automl.regression import regression_score

    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        regression_score(actual, predicted, metric=metric)
