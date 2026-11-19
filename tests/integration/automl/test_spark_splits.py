import pytest

from gmldf.core.config import MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef

pytestmark = pytest.mark.integration


def spec(task):
    return MLSpec.model_validate(
        {
            "task": task,
            "target": "target",
            "features": ["x"],
            "preprocessing": {"numeric": ["x"]},
            "algorithms": [
                {
                    "name": "pyspark.logistic_regression"
                    if task == "classification"
                    else "pyspark.linear_regression"
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "stratified_holdout" if task == "classification" else "random_holdout",
                "row_id_column": "id",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_spark_holdouts_are_disjoint_reproducible_and_preserve_all_rows(spark, task):
    from pyspark.sql import functions as F

    from gmldf.automl.spark_data import split_spark_data

    frame = (
        spark.range(120)
        .withColumn("x", F.col("id").cast("double"))
        .withColumn(
            "target",
            F.when(F.col("id") % 2 == 0, "a").otherwise("b")
            if task == "classification"
            else F.col("x") * 3,
        )
    )
    data = DatasetRef(
        id="raw",
        engine="spark",
        materialization="table",
        row_count=120,
        columns=[
            ColumnSpec(name="id", dtype="int64"),
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="target", dtype="string" if task == "classification" else "float64"),
        ],
    ).with_handle(frame)
    result = split_spark_data(data, spec(task))
    again = split_spark_data(data.with_handle(frame.repartition(3)), spec(task))
    parts = [result.train, result.validation, result.test]
    assert [d.row_count for d in parts] == [72, 24, 24]
    assert result.split_id == again.split_id
    for first, second in zip(parts, [again.train, again.validation, again.test], strict=True):
        assert first.handle.exceptAll(second.handle).count() == 0
        if task == "classification":
            assert first.handle.select("target").distinct().count() == 2
    assert result.train.handle.join(result.validation.handle, "id").count() == 0
    assert result.train.handle.join(result.test.handle, "id").count() == 0
    assert result.validation.handle.join(result.test.handle, "id").count() == 0
    combined = result.train.handle.union(result.validation.handle).union(result.test.handle)
    assert combined.exceptAll(frame).count() == 0 and frame.exceptAll(combined).count() == 0
    duplicate = data.with_handle(frame.withColumn("id", F.lit(1).cast("long")))
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        split_spark_data(duplicate, spec(task))
