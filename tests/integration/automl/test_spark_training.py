import pytest

from gmldf.core.config import MLSpec
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity

pytestmark = pytest.mark.integration


def inputs(spark, root, task="regression", refit=False):
    from pyspark.sql import functions as F

    from gmldf.automl.spark_training import SparkTrainer
    from gmldf.model_lifecycle import spark as lifecycle

    frame = spark.range(120).withColumn("x", (F.col("id") - 60).cast("double") / 30)
    frame = frame.withColumn(
        "target",
        F.when(F.col("x") < 0, "no").otherwise("yes")
        if task == "classification"
        else 3 * F.col("x") - 2,
    )
    data = DatasetRef(
        id="raw",
        engine="spark",
        materialization="table",
        row_count=120,
        source_version="v1",
        columns=[
            ColumnSpec(name="id", dtype="int64"),
            ColumnSpec(name="x", dtype="float64"),
            ColumnSpec(name="target", dtype="string" if task == "classification" else "float64"),
        ],
    ).with_handle(frame)
    spec = MLSpec.model_validate(
        {
            "task": task,
            "features": ["x"],
            "target": "target",
            "preprocessing": {"numeric": ["x"]},
            "algorithms": [
                {
                    "name": "pyspark.logistic_regression"
                    if task == "classification"
                    else "pyspark.linear_regression",
                    "parameters": {"maxIter": 50},
                    "search_space": {"regParam": [0.0, 0.1]},
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "tuning": {"max_trials": 2, "timeout_seconds": 60.0, "seed": 42},
            "refit_on_all_data": refit,
            "split": {
                "method": "stratified_holdout" if task == "classification" else "random_holdout",
                "row_id_column": "id",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=root.as_uri(),
        trusted_artifact_roots=[root.as_uri()],
        engine_session=spark,
        artifact_saver=lifecycle.save,
        allowed_capabilities=[c.id for c in SparkTrainer.capabilities]
        + [c.id for c in lifecycle.capabilities],
    )
    return data, spec, context


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("refit", [False, True])
def test_native_spark_training_returns_immutable_evaluated_and_separate_refit_models(
    spark, tmp_path, task, refit, monkeypatch
):
    from pyspark.ml import Pipeline
    from pyspark.sql import functions as F

    from gmldf.automl.spark_training import SparkTrainer
    from gmldf.model_lifecycle import spark as lifecycle

    data, spec, context = inputs(spark, tmp_path, task, refit)
    result = SparkTrainer().train(data, spec, context)
    assert len(result.candidates) == 2 and all(
        c.status == "succeeded" and c.fit_count == 1 for c in result.candidates
    )
    assert {c.algorithm for c in result.candidates} == {spec.algorithms[0].name}
    choose = max if task == "classification" else min
    assert result.assessment.validation_score == choose(
        c.validation_score for c in result.candidates
    )
    assert result.assessment.greater_is_better == (task == "classification")
    assert (
        result.assessment.test_score >= 0.9
        if task == "classification"
        else result.assessment.test_score < 1e-6
    )
    assert result.evaluated_fit.row_count == 96 and result.predictions.row_count == 24
    assert (
        result.assessment_fit_count == 1
        and result.pipeline.format == "gmldf.pyspark.pipeline.zip.v1"
    )
    assert result.assessment.model == result.evaluated_model
    assert result.model.uri.startswith("file:") and len(list(tmp_path.glob("*.gmldf.zip"))) == (
        2 if refit else 1
    )
    if refit:
        assert (
            result.refit_fit.row_count == 120
            and result.model == result.refit_model != result.evaluated_model
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    for denied in [
        context.model_copy(update={"trusted_artifact_roots": []}),
        context.model_copy(
            update={
                "allowed_capabilities": [
                    c for c in context.allowed_capabilities if c != "local_spark_pipeline_load"
                ]
            }
        ),
    ]:
        from gmldf.core.errors import FrameworkError

        with pytest.raises(FrameworkError, match="POLICY_DENIED"):
            lifecycle.load(result.model, denied)
    loaded = lifecycle.load(result.model, context)
    future = DatasetRef(
        id="features",
        engine="spark",
        materialization="table",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(spark.range(3).select((F.col("id").cast("double") - 1).alias("x")))
    prediction = loaded.predict(future)
    assert prediction.model == result.model and prediction.predictions.handle.count() == 3
    assert spark.range(2).count() == 2


def test_native_spark_training_cancellation_keeps_trial_evidence_without_artifacts(spark, tmp_path):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.spark_training import SparkTrainer

    data, spec, context = inputs(spark, tmp_path)
    stopped = False

    def record(event):
        nonlocal stopped
        if event.kind == "trial" and event.event == "succeeded":
            stopped = True

    context = context.model_copy(update={"cancelled": lambda: stopped, "event_recorder": record})
    with pytest.raises(TrainingFailure) as caught:
        SparkTrainer().train(data, spec, context)
    assert caught.value.cancelled and len(caught.value.trials) == 1
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))
    assert spark.range(2).count() == 2


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_spark_test_targets_cannot_change_validation_selection(
    spark, tmp_path, task, monkeypatch
):
    from dataclasses import replace

    from pyspark.sql import functions as F

    from gmldf.automl import spark_training as module
    from gmldf.automl.spark_data import split_spark_data

    data, spec, context = inputs(spark, tmp_path / "first", task)
    split = split_spark_data(data, spec)
    monkeypatch.setattr(module, "split_spark_data", lambda *args: split)
    first = module.SparkTrainer().train(data, spec, context)
    changed = split.test.handle.withColumn(
        "target",
        F.when(F.col("target") == "no", "yes").otherwise("no")
        if task == "classification"
        else F.col("target") * -100,
    )
    altered = replace(split, test=split.test.with_handle(changed))
    monkeypatch.setattr(module, "split_spark_data", lambda *args: altered)
    context = context.model_copy(update={"artifact_root": (tmp_path / "second").as_uri()})
    second = module.SparkTrainer().train(data, spec, context)
    assert [(c.parameters, c.validation_score) for c in first.candidates] == [
        (c.parameters, c.validation_score) for c in second.candidates
    ]
    assert first.pipeline.selected_trial_id == second.pipeline.selected_trial_id
    assert first.assessment.test_score != second.assessment.test_score
