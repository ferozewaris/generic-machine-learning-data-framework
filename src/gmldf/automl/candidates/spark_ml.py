"""Explicit native Spark linear candidates; caller-owned sessions and fitted stages."""

from dataclasses import dataclass, field
from functools import reduce
from operator import or_
from typing import Annotated

from pydantic import Field, ValidationError

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.processing.preprocessing import FeatureSpec
from gmldf.processing.spark import column, frame_input, nonfinite

DEPENDENCIES = {"pyspark": "4.3.0", "py4j": "0.10.9.9", "numpy": "2.4.6"}


class LinearParams(Spec):
    regParam: Annotated[float, Field(ge=0, le=10000)] = 0.1
    elasticNetParam: Annotated[float, Field(ge=0, le=1)] = 0.0
    maxIter: Annotated[int, Field(ge=1, le=10000)] = 100
    tol: Annotated[float, Field(gt=0, le=1)] = 1e-6


CAPABILITIES = tuple(
    Capability(
        id=f"spark_{variant}",
        operation="fit",
        engine="spark",
        profile="local",
        task=task,
        algorithm=f"pyspark.{variant}",
        status="verified",
        dependencies=DEPENDENCIES,
        install_extra="spark_ml",
    )
    for task, variant in (
        ("classification", "logistic_regression"),
        ("regression", "linear_regression"),
    )
)


def _inputs(dataset, features, signature=None):
    from pyspark.sql import functions as F

    if dataset.engine != "spark":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    frame, types = frame_input(dataset)
    selected = tuple(types[name] for name in features.features)
    if signature is not None and [(c.name, c.dtype) for c in selected] != [
        (c.name, c.dtype) for c in signature
    ]:
        raise ValueError("matching_feature_signature_required")
    invalid = []
    for name in features.numeric:
        value = column(name)
        if types[name].dtype not in {"int64", "float64"}:
            raise ValueError("numeric_features_required")
        invalid.append(F.abs(value.cast("double")) == F.lit(float("inf")))
        if types[name].dtype == "int64":
            converted = value.cast("double").try_cast("long")
            invalid.append(value.isNotNull() & (converted.isNull() | (converted != value)))
        if features.numeric_imputation == "none":
            invalid.append(value.isNull() | F.isnan(value))
    for name in features.categorical:
        if types[name].dtype != "string":
            raise ValueError("string_categories_required")
        invalid.append(column(name).isNull())
    rows = frame.count()
    if (
        not rows
        or dataset.row_count is not None
        and dataset.row_count != rows
        or frame.filter(reduce(or_, invalid)).limit(1).count()
    ):
        raise ValueError("nonempty_valid_feature_rows_required")
    return (
        frame.select(
            *[column(name).alias(f"gmldf_x_{i}") for i, name in enumerate(features.features)]
        ),
        selected,
        rows,
    )


@dataclass(frozen=True)
class SparkModel:
    task: str
    algorithm: str
    parameters: dict
    features: FeatureSpec
    input_signature: tuple[ColumnSpec, ...]
    classes: tuple[str | int, ...]
    fit_rows: int
    _pipeline: object = field(repr=False)

    def predict(self, dataset):
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F

        try:
            frame, _, rows = _inputs(dataset, self.features, self.input_signature)
            native = self._pipeline.transform(frame)
            dtype = (
                "string"
                if self.task == "classification" and type(self.classes[0]) is str
                else "int64"
                if self.task == "classification"
                else "float64"
            )
            prediction = column(
                "gmldf_output" if self.task == "classification" else "gmldf_prediction"
            )
            expressions = [
                prediction.cast(
                    "string" if dtype == "string" else "long" if dtype == "int64" else "double"
                ).alias("prediction")
            ]
            columns = [ColumnSpec(name="prediction", dtype=dtype, nullable=False)]
            if self.task == "classification":
                probabilities = vector_to_array(column("gmldf_probability"))
                for index in range(len(self.classes)):
                    name = f"probability_{index}"
                    expressions.append(probabilities[index].alias(name))
                    columns.append(ColumnSpec(name=name, dtype="float64", nullable=False))
            selected = native.select(*expressions)
            invalid = column("prediction").isNull()
            if self.task == "classification":
                total = F.lit(0.0)
                for index in range(len(self.classes)):
                    value = column(f"probability_{index}")
                    invalid = (
                        invalid | value.isNull() | nonfinite(value) | (value < 0) | (value > 1)
                    )
                    total = total + value
                invalid = invalid | (F.abs(total - 1.0) > 1e-6)
            else:
                invalid = invalid | nonfinite(column("prediction"))
            if selected.filter(invalid).limit(1).count():
                raise ValueError("finite_matching_predictions_required")
            return DatasetRef(
                id="predictions",
                engine="spark",
                materialization="table",
                columns=columns,
                row_count=rows,
                source_uri=dataset.source_uri,
                source_version=dataset.source_version,
            ).with_handle(selected)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause


def fit_spark(training, *, task, algorithm, target, features, parameters, context):
    CapabilityRegistry(CAPABILITIES).require(
        CapabilityRequest(
            operation="fit", engine=training.engine, profile="local", task=task, algorithm=algorithm
        ),
        allowed=context.allowed_capabilities,
        path="ml.algorithms",
    )
    try:
        parameters = LinearParams.model_validate(parameters).model_dump(mode="json")
        features = FeatureSpec.model_validate(features.model_dump())
    except (ValueError, AttributeError, ValidationError) as cause:
        raise ConfigError("ml", "valid_spark_candidate_configuration_required") from cause
    if context.cancelled is not None or context.deadline is not None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.spark_cancellation")
    if target in features.features:
        raise ConfigError("ml.features", "target_cannot_be_feature")
    if features.selector != "none" or features.categorical_imputation != "none":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.preprocessing")
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import (
        Imputer,
        IndexToString,
        OneHotEncoder,
        StandardScaler,
        StringIndexer,
        VectorAssembler,
    )
    from pyspark.ml.regression import LinearRegression

    try:
        original, types = frame_input(training)
        if (
            context.engine_session is not None
            and original.sparkSession is not context.engine_session
        ):
            raise ValueError("matching_caller_session_required")
        frame, signature, rows = _inputs(training, features)
        label = column(target)
        if types[target].dtype not in (
            {"string", "int64"} if task == "classification" else {"int64", "float64"}
        ):
            raise ValueError("supported_label_type_required")
        invalid = label.isNull()
        if types[target].dtype != "string":
            invalid = invalid | nonfinite(label.cast("double"))
            if task == "regression" and types[target].dtype == "int64":
                converted = label.cast("double").try_cast("long")
                invalid = invalid | converted.isNull() | (converted != label)
        if original.filter(invalid).limit(1).count():
            raise ValueError("finite_nonnull_labels_required")
        frame = original.select(
            *[column(name).alias(f"gmldf_x_{i}") for i, name in enumerate(features.features)],
            label.alias("gmldf_target"),
        )
        classes = ()
        if task == "classification":
            labels = StringIndexer(
                inputCol="gmldf_target", outputCol="gmldf_label", stringOrderType="alphabetAsc"
            ).fit(frame)
            classes = tuple(
                int(v) if types[target].dtype == "int64" else v for v in labels.labelsArray[0]
            )
            if len(classes) < 2:
                raise ValueError("multiple_training_classes_required")
            frame = labels.transform(frame)
        else:
            frame = frame.withColumn("gmldf_label", column("gmldf_target").cast("double"))
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.training") from cause
    try:
        stages, inputs = [], []
        numeric = [f"gmldf_x_{features.features.index(n)}" for n in features.numeric]
        if numeric:
            if features.numeric_imputation != "none":
                outputs = [f"gmldf_num_{i}" for i in range(len(numeric))]
                stages.append(
                    Imputer(
                        inputCols=numeric,
                        outputCols=outputs,
                        strategy=features.numeric_imputation,
                        relativeError=0.0,
                    )
                )
                numeric = outputs
            if features.scaler == "standard":
                stages.extend(
                    [
                        VectorAssembler(inputCols=numeric, outputCol="gmldf_numeric"),
                        StandardScaler(
                            inputCol="gmldf_numeric",
                            outputCol="gmldf_scaled",
                            withMean=True,
                            withStd=True,
                        ),
                    ]
                )
                numeric = ["gmldf_scaled"]
            inputs.extend(numeric)
        categorical = [f"gmldf_x_{features.features.index(n)}" for n in features.categorical]
        if categorical:
            indexed = [f"gmldf_index_{i}" for i in range(len(categorical))]
            encoded = [f"gmldf_encoded_{i}" for i in range(len(categorical))]
            ignore = features.unknown_categories == "ignore"
            stages.extend(
                [
                    StringIndexer(
                        inputCols=categorical,
                        outputCols=indexed,
                        stringOrderType="alphabetAsc",
                        handleInvalid="keep" if ignore else "error",
                    ),
                    OneHotEncoder(
                        inputCols=indexed,
                        outputCols=encoded,
                        handleInvalid="error",
                        dropLast=ignore,
                    ),
                ]
            )
            inputs.extend(encoded)
        stages.append(VectorAssembler(inputCols=inputs, outputCol="gmldf_features"))
        estimator = (
            LogisticRegression(
                family="multinomial",
                probabilityCol="gmldf_probability",
                rawPredictionCol="gmldf_raw",
            )
            if task == "classification"
            else LinearRegression(solver="normal", loss="squaredError")
        )
        estimator.setParams(
            featuresCol="gmldf_features",
            labelCol="gmldf_label",
            predictionCol="gmldf_prediction",
            **parameters,
        )
        stages.append(estimator)
        if task == "classification":
            stages.append(
                IndexToString(
                    inputCol="gmldf_prediction",
                    outputCol="gmldf_output",
                    labels=[str(c) for c in classes],
                )
            )
        pipeline = Pipeline(stages=stages).fit(frame)
        return SparkModel(task, algorithm, parameters, features, signature, classes, rows, pipeline)
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.fit") from cause


def score_spark(model, dataset, *, target, metric):
    import math

    from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
    from pyspark.sql import functions as F

    metrics = (
        {"accuracy": "accuracy", "log_loss": "logLoss"}
        if model.task == "classification"
        else {name: name for name in ("mae", "mse", "rmse", "r2")}
    )
    if metric not in metrics:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.evaluation.metric")
    try:
        _, _, rows = _inputs(dataset, model.features, model.input_signature)
        frame, types = frame_input(dataset)
        value = column(target)
        if model.task == "classification":
            expected = "string" if type(model.classes[0]) is str else "int64"
            if types[target].dtype != expected:
                raise ValueError("matching_class_label_type_required")
            values = []
            for index, label in enumerate(model.classes):
                values.extend([F.lit(label), F.lit(float(index))])
            label = F.create_map(*values)[value]
        else:
            if types[target].dtype not in {"int64", "float64"}:
                raise ValueError("numeric_target_required")
            label = value.cast("double")
            invalid = value.isNull() | nonfinite(label)
            if types[target].dtype == "int64":
                converted = label.try_cast("long")
                invalid = invalid | converted.isNull() | (converted != value)
            if frame.filter(invalid).limit(1).count():
                raise ValueError("finite_exact_real_target_required")
            if metric == "r2" and (rows < 2 or frame.select(value).distinct().limit(2).count() < 2):
                raise ValueError("r2_requires_nonconstant_multiple_rows")
        prepared = frame.select(
            *[column(name).alias(f"gmldf_x_{i}") for i, name in enumerate(model.features.features)],
            label.alias("gmldf_label"),
        )
        if prepared.filter(column("gmldf_label").isNull()).limit(1).count():
            raise ValueError("known_nonnull_labels_required")
        predicted = model._pipeline.transform(prepared)
        options = {
            "labelCol": "gmldf_label",
            "predictionCol": "gmldf_prediction",
            "metricName": metrics[metric],
        }
        evaluator = (
            MulticlassClassificationEvaluator(probabilityCol="gmldf_probability", **options)
            if model.task == "classification"
            else RegressionEvaluator(**options)
        )
        score = float(evaluator.evaluate(predicted))
        if not math.isfinite(score):
            raise ValueError("finite_metric_required")
        return score
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.evaluation.metric") from cause
