"""Bounded native Spark pipeline payloads; no host session or data rows serialized."""

import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from zipfile import ZIP_STORED, ZipFile

from pydantic import Field

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.spark_ml import DEPENDENCIES, LinearParams, SparkModel
from gmldf.core.config import Text
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, Manifest, PipelinePayload
from gmldf.processing.preprocessing import FeatureSpec

FORMAT = "gmldf.pyspark.pipeline.zip.v1"
MAX_NATIVE_BYTES = 256 * 1024 * 1024
MAX_NATIVE_FILES = 4096


class SparkState(Manifest):
    task: Literal["classification", "regression"]
    algorithm: Text
    parameters: LinearParams
    features: FeatureSpec
    input_signature: Annotated[list[ColumnSpec], Field(min_length=1)]
    classes: list[str | int]
    fit_rows: Annotated[int, Field(gt=0)]
    seed: int | None


def serialize_spark_pipeline(model, selected, *, session):
    from pyspark.ml import PipelineModel

    if (
        type(model) is not SparkModel
        or type(model._pipeline) is not PipelineModel
        or model.algorithm != selected.algorithm
        or model.parameters != selected.parameters
    ):
        raise FrameworkError("DATA_INVALID", path="ml.model")
    try:
        state = SparkState(
            task=model.task,
            algorithm=model.algorithm,
            parameters=LinearParams.model_validate(model.parameters),
            features=model.features,
            input_signature=list(model.input_signature),
            classes=list(model.classes),
            fit_rows=model.fit_rows,
            seed=selected.seed,
        )
        metadata = state.model_dump_json().encode()
        with TemporaryDirectory(prefix="gmldf-spark-save-") as folder:
            root = Path(folder)
            model._pipeline.write().session(session).save(str(root / "pipeline"))
            files = sorted(p for p in root.rglob("*") if p.is_file())
            if (
                len(files) + 1 > MAX_NATIVE_FILES
                or sum(p.stat().st_size for p in files) + len(metadata) > MAX_NATIVE_BYTES
            ):
                raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline")
            with io.BytesIO() as stream:
                with ZipFile(stream, "w", compression=ZIP_STORED, allowZip64=False) as archive:
                    archive.writestr("gmldf-model.json", metadata)
                    for path in files:
                        archive.write(path, path.relative_to(root).as_posix())
                content = stream.getvalue()
        if len(content) > MAX_NATIVE_BYTES:
            raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline")
        return PipelinePayload(
            task=model.task,
            format=FORMAT,
            selected_trial_id=selected.trial_id,
            dependencies={**DEPENDENCIES, **runtime_dependencies()},
            preprocessing=[model.features.model_dump_json()],
            class_labels=list(model.classes),
            checksum="sha256:" + hashlib.sha256(content).hexdigest(),
        ).with_content(content)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause
