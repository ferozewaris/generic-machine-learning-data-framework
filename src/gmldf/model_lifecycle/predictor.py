"""Batch forecasts from an already loaded pipeline and its exact input signature."""

from dataclasses import dataclass, field

from gmldf.automl.candidates.profiles import NAIVE_LAST
from gmldf.core.capabilities import Capability
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, DatasetRef, FitData, PredictionResult

LOCAL_PREDICT = Capability(
    id="local_forecast_predict",
    operation="predict",
    engine="pandas",
    profile="local",
    status="verified",
    dependencies=NAIVE_LAST.dependencies,
    install_extra="pandas",
)


@dataclass(frozen=True)
class Predictor:
    model: ArtifactRef
    feature_signature: tuple[ColumnSpec, ...]
    fit: FitData
    _native: object = field(repr=False)

    def predict(self, dataset: DatasetRef) -> PredictionResult:
        import pandas as pd

        try:
            frame = dataset.handle
            metadata = DatasetRef.model_validate_json(dataset.model_dump_json())
            if metadata.engine != "pandas":
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
            if (
                metadata.materialization != "memory"
                or tuple(metadata.columns) != self.feature_signature
                or not isinstance(frame, pd.DataFrame)
                or frame.empty
                or list(frame.columns) != [column.name for column in self.feature_signature]
                or (metadata.row_count is not None and metadata.row_count != len(frame))
            ):
                raise ValueError("exact_feature_signature_required")
            times = frame[self.feature_signature[0].name]
            if (
                not pd.api.types.is_datetime64_any_dtype(times.dtype)
                or times.dt.tz is None
                or times.isna().any()
            ):
                raise ValueError("aware_nonnull_timestamps_required")
            dates = pd.DatetimeIndex(times).copy(deep=True)
            if not (dates == self._native.future_dates(len(frame))).all():
                raise ValueError("exact_future_grid_required")
            predictions = self._native.forecast(len(frame))
            reference = DatasetRef(
                id="predictions",
                engine="pandas",
                materialization="memory",
                columns=[
                    ColumnSpec(name="timestamp", dtype="timestamp", nullable=False),
                    ColumnSpec(name="prediction", dtype="float64", nullable=False),
                ],
                row_count=len(predictions),
                source_uri=metadata.source_uri,
                source_version=metadata.source_version,
            ).with_handle(predictions)
            return PredictionResult(model=self.model, predictions=reference)
        except FrameworkError:
            raise
        except MemoryError as cause:
            raise FrameworkError("RESOURCE_LIMIT", path="model.predict") from cause
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause
