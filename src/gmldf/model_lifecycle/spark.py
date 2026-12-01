"""Current-host Spark model bundles and trusted native batch prediction."""

from dataclasses import dataclass, field
from functools import reduce
from operator import or_
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from gmldf.automl.candidates.spark_ml import DEPENDENCIES, SparkModel
from gmldf.automl.candidates.spark_persistence import FORMAT
from gmldf.automl.spark_workers import require_spark_session
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, ModelSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, DatasetRef, FitData, PredictionResult, SafeURI
from gmldf.model_lifecycle import local
from gmldf.model_lifecycle.spark_pipeline import SPARK_DESERIALIZE, load_spark_pipeline
from gmldf.processing.spark import column, frame_input

LOAD = local.LOCAL_LOAD.model_copy(update={"engine": "spark"})
PREDICT = Capability(
    id="spark_pipeline_predict",
    operation="predict",
    engine="spark",
    profile="local",
    status="verified",
    dependencies=DEPENDENCIES,
    install_extra="spark_ml",
)
capabilities = (local.SPARK_SAVE, LOAD, SPARK_DESERIALIZE, PREDICT)
save = local.save
resolve = local.resolve


def validate_save(context):
    local.validate_save(context, engine="spark")


def validate_load(model, context):
    try:
        uri = TypeAdapter(SafeURI).validate_python(model.uri, strict=True)
    except (ValueError, AttributeError, TypeError) as cause:
        raise ConfigError("model.uri", "absolute_credential_free_uri_required") from cause
    registry = CapabilityRegistry(capabilities)
    for operation in ("load", "deserialize", "predict"):
        registry.require(
            CapabilityRequest(operation=operation, engine="spark", profile="local"),
            allowed=context.allowed_capabilities,
            path="model.uri",
        )
    if urlsplit(uri).scheme != "file":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.uri")
    if not context.trusted_artifact_roots:
        raise FrameworkError("POLICY_DENIED", path="trusted_artifact_roots")
    if context.cancelled is not None or context.deadline is not None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.spark_cancellation")
    require_spark_session(context.engine_session)


@dataclass(frozen=True)
class SparkPredictor:
    model: ArtifactRef
    feature_signature: tuple[ColumnSpec, ...]
    fit: FitData
    _native: SparkModel = field(repr=False)

    @property
    def classes(self):
        return self._native.classes

    def validate_features(self, dataset):
        try:
            metadata = DatasetRef.model_validate_json(dataset.model_dump_json(warnings=False))
            if metadata.engine != "spark":
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
            frame, _ = frame_input(dataset)
            if metadata.materialization != "table" or [
                (c.name, c.dtype) for c in metadata.columns
            ] != [(c.name, c.dtype) for c in self.feature_signature]:
                raise ValueError("matching_native_feature_signature_required")
            invalid = [column(c.name).isNull() for c in self.feature_signature if not c.nullable]
            if invalid and frame.filter(reduce(or_, invalid)).limit(1).count():
                raise ValueError("nonnull_features_required")
            return metadata.model_copy(
                update={"columns": list(self.feature_signature)}
            ).with_handle(frame)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.features") from cause

    def predict(self, dataset):
        return PredictionResult(
            model=self.model, predictions=self._native.predict(self.validate_features(dataset))
        )


def load(reference, context):
    validate_load(ModelSpec(uri=reference.uri), context)
    result = local.read_bundle(reference, context).training_result
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    pipeline = result.pipeline
    if (
        pipeline is None
        or pipeline.format != FORMAT
        or pipeline.task not in {"classification", "regression"}
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.pipeline")
    selected = next(c for c in result.candidates if c.trial_id == pipeline.selected_trial_id)
    dtype = (
        "string"
        if pipeline.class_labels and type(pipeline.class_labels[0]) is str
        else "int64"
        if pipeline.task == "classification"
        else "float64"
    )
    columns = [
        ColumnSpec(name="prediction", dtype=dtype, nullable=False),
        *[
            ColumnSpec(name=f"probability_{i}", dtype="float64", nullable=False)
            for i in range(len(pipeline.class_labels))
        ],
    ]
    if (
        selected.status != "succeeded"
        or fit.cutoff is not None
        or result.predictions.engine != "spark"
        or result.predictions.columns != columns
    ):
        raise FrameworkError("DATA_INVALID", path="model.pipeline")
    native = load_spark_pipeline(
        pipeline,
        selected=selected,
        signature=result.feature_signature,
        fit_rows=fit.row_count,
        context=context,
    )
    return SparkPredictor(reference, tuple(result.feature_signature), fit, native)
