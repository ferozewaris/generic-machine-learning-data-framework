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
