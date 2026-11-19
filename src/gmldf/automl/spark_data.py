"""Explicit native Spark holdouts with stable identities and exact cohort sizes."""

import hashlib
import json
from dataclasses import dataclass

from gmldf.automl.classification import StratifiedSplitSpec, validate_classification_spec
from gmldf.automl.regression import RandomSplitSpec, validate_regression_spec
from gmldf.core.config import ConfigError, MLSpec, Text
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef
from gmldf.processing.spark import column, frame_input, nonfinite


class SparkClassificationSplit(StratifiedSplitSpec):
    row_id_column: Text


class SparkRegressionSplit(RandomSplitSpec):
    row_id_column: Text


def validate_spark_spec(spec):
    try:
        spec = MLSpec.model_validate(spec.model_dump())
        model, validator, algorithm, metrics = {
            "classification": (
                SparkClassificationSplit,
                validate_classification_spec,
                "pyspark.logistic_regression",
                {"accuracy", "log_loss"},
            ),
            "regression": (
                SparkRegressionSplit,
                validate_regression_spec,
                "pyspark.linear_regression",
                {"mae", "mse", "rmse", "r2"},
            ),
        }[spec.task]
        split = model.model_validate(spec.split)
    except (ValueError, AttributeError, KeyError) as cause:
        raise ConfigError("ml.split", "explicit_spark_holdout_and_row_identity_required") from cause
    validator(spec.model_copy(update={"split": split.model_dump(exclude={"row_id_column"})}))
    if any(candidate.name != algorithm for candidate in spec.algorithms):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.algorithms")
    if spec.evaluation.metric not in metrics:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.evaluation.metric")
    if split.row_id_column in [spec.target, *spec.features]:
        raise ConfigError("ml.split.row_id_column", "identity_cannot_be_learned_or_target")
    return split


@dataclass(frozen=True)
class SparkData:
    train: DatasetRef
    validation: DatasetRef
    test: DatasetRef
    target: str
    split_id: str
    row_id_column: str


def split_spark_data(dataset, spec):
    split = validate_spark_spec(spec)
    if dataset.engine != "spark":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    try:
        frame, types = frame_input(dataset)
        row_id = split.row_id_column
        if types[row_id].dtype not in {"int64", "string"}:
            raise ValueError("discrete_row_identity_required")
        allowed = {"int64", "string"} if spec.task == "classification" else {"int64", "float64"}
        if types[spec.target].dtype not in allowed:
            raise ValueError("supported_target_type_required")
        total = frame.count()
        if not total or dataset.row_count is not None and dataset.row_count != total:
            raise ValueError("matching_nonempty_source_required")
        invalid = column(row_id).isNull() | column(spec.target).isNull()
        if spec.task == "regression":
            invalid = invalid | nonfinite(column(spec.target).cast("double"))
        if frame.filter(invalid).limit(1).count():
            raise ValueError("nonnull_id_and_valid_target_required")
        identities = frame.select(
            column(row_id).alias("gmldf_id"), column(spec.target).alias("gmldf_stratum")
        )
        if (
            identities.groupBy("gmldf_id")
            .agg(F.count(F.lit(1)).alias("gmldf_n"))
            .filter("gmldf_n > 1")
            .limit(1)
            .count()
        ):
            raise ValueError("unique_row_identity_required")
        if (
            spec.task == "classification"
            and identities.select("gmldf_stratum").distinct().limit(2).count() < 2
        ):
            raise ValueError("multiple_classes_required")
        partitions = [column("gmldf_stratum")] if spec.task == "classification" else []
        strata = Window.partitionBy(*partitions)
        ordering = strata.orderBy(
            F.xxhash64(column("gmldf_id"), F.lit(split.seed)), column("gmldf_id")
        )
        # Rank only identities/labels; distributed feature rows are joined back by identity.
        positions = identities.withColumn(
            "gmldf_position", F.row_number().over(ordering)
        ).withColumn("gmldf_size", F.count(F.lit(1)).over(strata))
        validation = F.floor(column("gmldf_size") * F.lit(split.validation_fraction))
        test = F.floor(column("gmldf_size") * F.lit(split.test_fraction))
        train = column("gmldf_size") - validation - test
        if positions.filter((validation < 1) | (test < 1) | (train < 1)).limit(1).count():
            raise ValueError("nonempty_per_stratum_holdouts_required")
        positions = positions.withColumn(
            "gmldf_cohort",
            F.when(column("gmldf_position") <= train, 0)
            .when(column("gmldf_position") <= train + validation, 1)
            .otherwise(2),
        )
        cohorts = []
        for index in range(3):
            ids = positions.filter(column("gmldf_cohort") == index).select(
                column("gmldf_id").alias(row_id)
            )
            selected = frame.join(ids, on=row_id, how="inner").select(
                *[column(c.name) for c in dataset.columns]
            )
            cohorts.append(
                dataset.model_copy(update={"row_count": selected.count()}).with_handle(selected)
            )
        identity = {
            "dataset": dataset.id,
            "source_version": dataset.source_version,
            "split": split.model_dump(),
            "rows": [c.row_count for c in cohorts],
        }
        split_id = (
            "sha256:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        )
        return SparkData(*cohorts, spec.target, split_id, row_id)
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.split") from cause
