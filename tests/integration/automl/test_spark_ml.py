import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.preprocessing import FeatureSpec

pytestmark = pytest.mark.integration


def context(spark=None):
    from gmldf.automl.candidates.spark_ml import CAPABILITIES

    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/spark-ml",
        engine_session=spark,
        allowed_capabilities=[c.id for c in CAPABILITIES],
    )


@pytest.mark.parametrize(
    "task,algorithm",
    [
        ("classification", "pyspark.logistic_regression"),
        ("regression", "pyspark.linear_regression"),
    ],
)
def test_spark_native_pipeline_fits_only_training_rows_without_driver_collection(
    spark, tmp_path, task, algorithm
):
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import ImputerModel, StringIndexerModel
    from pyspark.sql import functions as F

    from gmldf.automl.candidates.spark_ml import fit_spark

    frame = spark.range(80).withColumn("x", (F.col("id") - 40).cast("double") / 20)
    frame = frame.withColumn(
        "category",
        F.when((F.col("id") >= 60) & F.lit(task == "classification"), "unseen").otherwise(
            (F.col("id") % 2).cast("string")
        ),
    )
    frame = frame.withColumn(
        "target",
        F.when(F.col("x") < 0, "no").otherwise("yes")
        if task == "classification"
        else 3 * F.col("x") - 2,
    )
    frame = frame.withColumn(
        "x", F.when(F.col("id") == 0, F.lit(None).cast("double")).otherwise(F.col("x"))
    )
    columns = [
        ColumnSpec(name="id", dtype="int64"),
        ColumnSpec(name="x", dtype="float64"),
        ColumnSpec(name="category", dtype="string"),
        ColumnSpec(name="target", dtype="string" if task == "classification" else "float64"),
    ]
    training = DatasetRef(
        id="train", engine="spark", materialization="table", columns=columns, row_count=60
    ).with_handle(frame.filter("id < 60"))
    features = FeatureSpec(
        features=["x", "category"],
        numeric=["x"],
        categorical=["category"],
        numeric_imputation="mean",
        unknown_categories="ignore",
        scaler="standard",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("driver_dataframe_collection")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(training.handle), "collect", forbidden)
        patch.setattr(type(training.handle), "toPandas", forbidden)
        model = fit_spark(
            training,
            task=task,
            algorithm=algorithm,
            target="target",
            features=features,
            parameters={"regParam": 0.0, "maxIter": 100},
            context=context(spark),
        )
        inputs = DatasetRef(
            id="features",
            engine="spark",
            materialization="table",
            columns=columns[1:3],
            row_count=20,
        ).with_handle(frame.filter("id >= 60").select("x", "category"))
        predicted = model.predict(inputs)
    assert model.fit_rows == 60 and isinstance(model._pipeline, PipelineModel)
    indexer = next(s for s in model._pipeline.stages if isinstance(s, StringIndexerModel))
    assert indexer.labelsArray == [["0", "1"]]
    imputer = next(s for s in model._pipeline.stages if isinstance(s, ImputerModel))
    assert imputer.surrogateDF.first()[0] == pytest.approx(
        training.handle.agg(F.avg("x")).first()[0]
    )
    assert predicted.engine == "spark" and predicted.handle.count() == 20
    if task == "classification":
        assert (
            model.classes == ("no", "yes")
            and predicted.handle.filter("prediction != 'yes'").count() == 0
        )
    else:
        assert predicted.handle.agg(F.min("prediction")).first()[0] > 0.5
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        model.predict(inputs.model_copy(update={"row_count": 21}))
    from gmldf.automl.candidates.spark_ml import score_spark

    heldout = training.model_copy(update={"row_count": 20}).with_handle(frame.filter("id >= 60"))
    if task == "classification":
        assert score_spark(model, heldout, target="target", metric="accuracy") == 1.0
        assert score_spark(model, heldout, target="target", metric="log_loss") < 0.5
    else:
        assert score_spark(model, heldout, target="target", metric="mae") < 0.5
        assert score_spark(model, heldout, target="target", metric="r2") > 0.8
    from gmldf.automl.candidates.spark_persistence import serialize_spark_pipeline
    from gmldf.core.types import CandidateRecord
    from gmldf.model_lifecycle.spark_pipeline import SPARK_DESERIALIZE, load_spark_pipeline

    selected = CandidateRecord(
        trial_id="trial_0",
        algorithm=algorithm,
        parameters=model.parameters,
        status="succeeded",
        validation_score=0.1,
        seed=42,
    )
    payload = serialize_spark_pipeline(model, selected, session=spark)
    load_context = context(spark).model_copy(
        update={"allowed_capabilities": [SPARK_DESERIALIZE.id]}
    )
    restored = load_spark_pipeline(
        payload,
        selected=selected,
        signature=model.input_signature,
        fit_rows=model.fit_rows,
        context=load_context,
    )
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED") as unsupported:
        load_spark_pipeline(
            payload,
            selected=selected,
            signature=model.input_signature,
            fit_rows=model.fit_rows,
            context=load_context.model_copy(update={"cancelled": lambda: False}),
        )
    assert unsupported.value.error.path == "execution.spark_cancellation"
    with pytest.MonkeyPatch.context() as patch:

        def no_native_load(*args, **kwargs):
            raise AssertionError("native_load_before_authorization_or_identity")

        patch.setattr(PipelineModel, "read", no_native_load)
        with pytest.raises(FrameworkError, match="POLICY_DENIED"):
            load_spark_pipeline(
                payload,
                selected=selected,
                signature=model.input_signature,
                fit_rows=model.fit_rows,
                context=load_context.model_copy(update={"allowed_capabilities": []}),
            )
        with pytest.raises(FrameworkError, match="DATA_INVALID"):
            load_spark_pipeline(
                payload,
                selected=selected,
                signature=model.input_signature,
                fit_rows=model.fit_rows + 1,
                context=load_context,
            )
    with pytest.MonkeyPatch.context() as patch:
        from pyspark.ml import Pipeline

        patch.setattr(Pipeline, "fit", forbidden)
        assert restored.predict(inputs).handle.exceptAll(predicted.handle).count() == 0
    assert spark.range(2).count() == 2


def test_spark_adapter_rejects_unverified_cancellation_before_frame_access():
    from gmldf.automl.candidates.spark_ml import fit_spark

    data = DatasetRef(id="raw", engine="spark", materialization="table", columns=[])
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED") as caught:
        fit_spark(
            data,
            task="regression",
            algorithm="pyspark.linear_regression",
            target="y",
            features=FeatureSpec(features=["x"], numeric=["x"]),
            parameters={},
            context=context().model_copy(update={"cancelled": lambda: False}),
        )
    assert caught.value.error.path == "execution.spark_cancellation"


def test_spark_native_prediction_rejects_finite_inputs_that_overflow_predictions(spark):
    from pyspark.sql import functions as F

    from gmldf.automl.candidates.spark_ml import fit_spark

    frame = spark.range(20).select(F.col("id").cast("double").alias("x"))
    frame = frame.withColumn("target", 3 * F.col("x") + 1)
    data = DatasetRef(
        id="train",
        engine="spark",
        materialization="table",
        row_count=20,
        columns=[ColumnSpec(name="x", dtype="float64"), ColumnSpec(name="target", dtype="float64")],
    ).with_handle(frame)
    model = fit_spark(
        data,
        task="regression",
        algorithm="pyspark.linear_regression",
        target="target",
        features=FeatureSpec(features=["x"], numeric=["x"]),
        parameters={"regParam": 0.0},
        context=context(spark),
    )
    inputs = DatasetRef(
        id="features",
        engine="spark",
        materialization="table",
        row_count=1,
        columns=data.columns[:1],
    ).with_handle(spark.range(1).select(F.lit(1e308).alias("x")))
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        model.predict(inputs)
