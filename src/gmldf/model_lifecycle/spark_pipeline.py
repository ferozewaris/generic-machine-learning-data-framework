"""Closed native Spark pipeline decoding with bounded, owned archive extraction."""

import io
import json
import re
import stat
import struct
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.spark_ml import DEPENDENCIES, SparkModel
from gmldf.automl.candidates.spark_persistence import (
    FORMAT,
    MAX_NATIVE_BYTES,
    MAX_NATIVE_FILES,
    SparkState,
)
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.model_lifecycle.bundles import MAX_METADATA_BYTES, _unique_object, checksum

SPARK_DESERIALIZE = Capability(
    id="local_spark_pipeline_load",
    operation="deserialize",
    engine="spark",
    profile="local",
    status="verified",
    dependencies=DEPENDENCIES,
    install_extra="spark_ml",
)
_ALLOWED = {
    "org.apache.spark.ml." + name
    for name in (
        "PipelineModel",
        "feature.ImputerModel",
        "feature.VectorAssembler",
        "feature.StandardScalerModel",
        "feature.StringIndexerModel",
        "feature.OneHotEncoderModel",
        "feature.IndexToString",
        "classification.LogisticRegressionModel",
        "regression.LinearRegressionModel",
    )
}
_UID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,255}\Z")


def _extract(content, root):
    if not isinstance(content, bytes) or not 22 <= len(content) <= MAX_NATIVE_BYTES:
        raise ValueError("bounded_native_archive_required")
    end = struct.unpack_from("<4s4H2LH", content, len(content) - 22)
    if (
        end[0] != b"PK\x05\x06"
        or end[1:3] != (0, 0)
        or end[3] != end[4]
        or not 1 <= end[4] <= MAX_NATIVE_FILES
        or end[5] + end[6] != len(content) - 22
        or end[7]
    ):
        raise ValueError("bounded_single_disk_archive_required")
    with ZipFile(io.BytesIO(content)) as archive:
        infos = archive.infolist()
        if (
            len(infos) != end[4]
            or len({i.filename for i in infos}) != len(infos)
            or sum(i.file_size for i in infos) > MAX_NATIVE_BYTES
        ):
            raise ValueError("bounded_unique_archive_entries_required")
        for info in infos:
            path = PurePosixPath(info.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != info.filename
                or len(path.parts) > 16
                or len(info.filename) > 4096
                or info.is_dir()
                or info.compress_type != ZIP_STORED
                or info.compress_size != info.file_size
                or stat.S_ISLNK(info.external_attr >> 16)
                or info.flag_bits & 1
                or not (info.filename == "gmldf-model.json" or path.parts[0] == "pipeline")
            ):
                raise ValueError("regular_owned_native_paths_required")
            if "metadata" in path.parts and not (
                path.name.startswith("part-")
                or path.name == "_SUCCESS"
                or path.name.startswith(".")
                and path.name.endswith(".crc")
            ):
                raise ValueError("canonical_native_metadata_files_required")
            data = archive.read(info)
            if info.filename == "gmldf-model.json" or (
                "metadata" in path.parts and path.name.startswith("part-")
            ):
                if len(data) > MAX_METADATA_BYTES:
                    raise ValueError("bounded_native_metadata_required")
                metadata = json.loads(data, object_pairs_hook=_unique_object)
                if info.filename == "gmldf-model.json":
                    state = SparkState.model_validate(metadata)
                else:
                    if (
                        metadata.get("class") not in _ALLOWED
                        or not _UID.fullmatch(metadata.get("uid", ""))
                        or metadata.get("sparkVersion") != "4.3.0"
                    ):
                        raise ValueError("approved_native_class_required")
                    if metadata.get("class") == "org.apache.spark.ml.PipelineModel":
                        params = metadata.get("paramMap", {})
                        uids = params.get("stageUids")
                        if (
                            path.parts[1] != "metadata"
                            or params.get("language") is not None
                            or not isinstance(uids, list)
                            or not uids
                            or len(uids) > 16
                            or len(set(uids)) != len(uids)
                            or any(not isinstance(u, str) or not _UID.fullmatch(u) for u in uids)
                        ):
                            raise ValueError("closed_java_pipeline_required")
            target = root.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)
        if (
            not (root / "pipeline/metadata").is_dir()
            or "gmldf-model.json" not in archive.namelist()
        ):
            raise ValueError("complete_native_archive_required")
        return state


def load_spark_pipeline(payload, *, selected, signature, fit_rows, context):
    CapabilityRegistry([SPARK_DESERIALIZE]).require(
        CapabilityRequest(operation="deserialize", engine="spark", profile="local"),
        allowed=context.allowed_capabilities,
        path="model.pipeline",
    )
    if payload.dependencies != {**DEPENDENCIES, **runtime_dependencies()}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.dependencies")
    if context.cancelled is not None or context.deadline is not None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.spark_cancellation")
    from pyspark.sql import SparkSession

    session = context.engine_session
    if (
        not isinstance(session, SparkSession)
        or session.version != "4.3.0"
        or session.sparkContext.master != "local"
        and not session.sparkContext.master.startswith("local[")
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.engine_session")
    try:
        import numpy as np
        from pyspark.ml import PipelineModel
        from pyspark.ml.classification import LogisticRegressionModel
        from pyspark.ml.feature import (
            ImputerModel,
            IndexToString,
            OneHotEncoderModel,
            StandardScalerModel,
            StringIndexerModel,
            VectorAssembler,
        )
        from pyspark.ml.regression import LinearRegressionModel

        if (
            payload.format != FORMAT
            or payload.checksum != checksum(payload.content)
            or payload.selected_trial_id != selected.trial_id
        ):
            raise ValueError("matching_native_payload_required")
        with TemporaryDirectory(prefix="gmldf-spark-load-") as folder:
            root = Path(folder)
            state = _extract(payload.content, root)
            variant = (
                "logistic_regression" if state.task == "classification" else "linear_regression"
            )
            if (
                state.task != payload.task
                or state.algorithm != "pyspark." + variant
                or state.algorithm != selected.algorithm
                or state.seed != selected.seed
                or state.parameters.model_dump(mode="json") != selected.parameters
                or state.fit_rows != fit_rows
                or tuple(state.input_signature) != tuple(signature)
                or state.features.features != [c.name for c in signature]
                or payload.preprocessing != [state.features.model_dump_json()]
                or payload.class_labels != state.classes
                or state.features.selector != "none"
                or state.features.categorical_imputation != "none"
            ):
                raise ValueError("matching_native_fit_identity_required")
            classes = tuple(state.classes)
            if state.task == "classification":
                if (
                    len(classes) < 2
                    or type(classes[0]) not in {str, int}
                    or any(type(c) is not type(classes[0]) for c in classes)
                    or len(set(classes)) != len(classes)
                    or list(map(str, classes)) != sorted(map(str, classes))
                ):
                    raise ValueError("canonical_native_class_order_required")
            elif classes:
                raise ValueError("regression_has_no_classes")
            native = PipelineModel.read().session(session).load(str(root / "pipeline"))
        stages = iter(native.stages)

        def take(kind, **parameters):
            stage = next(stages)
            if type(stage) is not kind or any(
                stage.getOrDefault(k) != v for k, v in parameters.items()
            ):
                raise ValueError("matching_native_stage_required")
            return stage

        spec = state.features
        numeric = [f"gmldf_x_{spec.features.index(n)}" for n in spec.numeric]
        inputs = []
        if numeric:
            if spec.numeric_imputation != "none":
                outputs = [f"gmldf_num_{i}" for i in range(len(numeric))]
                take(
                    ImputerModel,
                    inputCols=numeric,
                    outputCols=outputs,
                    strategy=spec.numeric_imputation,
                )
                numeric = outputs
            if spec.scaler == "standard":
                take(
                    VectorAssembler,
                    inputCols=numeric,
                    outputCol="gmldf_numeric",
                    handleInvalid="error",
                )
                scaler = take(
                    StandardScalerModel,
                    inputCol="gmldf_numeric",
                    outputCol="gmldf_scaled",
                    withMean=True,
                    withStd=True,
                )
                if (
                    len(scaler.mean) != len(numeric)
                    or len(scaler.std) != len(numeric)
                    or not np.isfinite(scaler.mean.toArray()).all()
                    or not np.isfinite(scaler.std.toArray()).all()
                    or (scaler.std.toArray() < 0).any()
                ):
                    raise ValueError("finite_numeric_scaler_required")
                numeric = ["gmldf_scaled"]
            inputs.extend(numeric)
        width = len(spec.numeric)
        if spec.categorical:
            categories = [f"gmldf_x_{spec.features.index(n)}" for n in spec.categorical]
            indexed = [f"gmldf_index_{i}" for i in range(len(categories))]
            encoded = [f"gmldf_encoded_{i}" for i in range(len(categories))]
            ignore = spec.unknown_categories == "ignore"
            indexer = take(
                StringIndexerModel,
                inputCols=categories,
                outputCols=indexed,
                stringOrderType="alphabetAsc",
                handleInvalid="keep" if ignore else "error",
            )
            encoder = take(
                OneHotEncoderModel,
                inputCols=indexed,
                outputCols=encoded,
                handleInvalid="error",
                dropLast=ignore,
            )
            sizes = [len(values) for values in indexer.labelsArray]
            if (
                len(sizes) != len(categories)
                or any(not n for n in sizes)
                or encoder.categorySizes != [n + int(ignore) for n in sizes]
            ):
                raise ValueError("matching_fitted_categories_required")
            width += sum(sizes)
            inputs.extend(encoded)
        take(VectorAssembler, inputCols=inputs, outputCol="gmldf_features", handleInvalid="error")
        options = dict(
            featuresCol="gmldf_features",
            labelCol="gmldf_label",
            predictionCol="gmldf_prediction",
            fitIntercept=True,
            standardization=True,
            **state.parameters.model_dump(),
        )
        if state.task == "classification":
            estimator = take(
                LogisticRegressionModel,
                family="multinomial",
                probabilityCol="gmldf_probability",
                rawPredictionCol="gmldf_raw",
                **options,
            )
            if (
                estimator.numClasses != len(classes)
                or not np.isfinite(estimator.coefficientMatrix.toArray()).all()
                or not np.isfinite(estimator.interceptVector.toArray()).all()
            ):
                raise ValueError("matching_finite_classifier_required")
            take(
                IndexToString,
                inputCol="gmldf_prediction",
                outputCol="gmldf_output",
                labels=list(map(str, classes)),
            )
        else:
            estimator = take(LinearRegressionModel, solver="normal", loss="squaredError", **options)
            if not np.isfinite(estimator.coefficients.toArray()).all() or not np.isfinite(
                estimator.intercept
            ):
                raise ValueError("finite_regressor_required")
        if estimator.numFeatures != width or next(stages, None) is not None:
            raise ValueError("matching_fitted_feature_width_required")
        return SparkModel(
            state.task,
            state.algorithm,
            state.parameters.model_dump(mode="json"),
            spec,
            tuple(state.input_signature),
            classes,
            state.fit_rows,
            native,
        )
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause
