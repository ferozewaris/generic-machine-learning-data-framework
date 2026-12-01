"""Batch forecasts from an already loaded pipeline and its exact input signature."""

from dataclasses import dataclass, field
from datetime import datetime

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, DatasetRef, FitData, PredictionResult
from gmldf.model_lifecycle.profiles import LOCAL_PREDICT as LOCAL_PREDICT


def validate_fit_cutoff(native, fit):
    cutoff = getattr(native, "fit_cutoff", None)
    time_column = getattr(native, "fit_time_column", None)
    if cutoff != fit.cutoff or (cutoff is None) != (time_column is None):
        raise ValueError("matching_fitted_cutoff_required")
    if cutoff is not None and (
        not isinstance(cutoff, datetime)
        or cutoff.tzinfo is None
        or cutoff.utcoffset().total_seconds() != 0
        or type(time_column) is not str
        or not time_column
        or time_column in [c.name for c in native.preprocessing.input_signature]
    ):
        raise ValueError("explicit_utc_auxiliary_fit_time_required")


@dataclass(frozen=True)
class Predictor:
    model: ArtifactRef
    feature_signature: tuple[ColumnSpec, ...]
    fit: FitData
    _native: object = field(repr=False)

    def validate_features(self, dataset: DatasetRef) -> DatasetRef:
        """Verify batch features before refining source nullability to the stored signature."""
        import pandas as pd

        try:
            metadata = DatasetRef.model_validate_json(dataset.model_dump_json(warnings=False))
            frame = dataset.handle
            if metadata.engine != "pandas":
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
            if (
                metadata.materialization != "memory"
                or not isinstance(frame, pd.DataFrame)
                or list(frame.columns) != [column.name for column in self.feature_signature]
                or [(column.name, column.dtype) for column in metadata.columns]
                != [(column.name, column.dtype) for column in self.feature_signature]
                or (metadata.row_count is not None and metadata.row_count != len(frame))
                or any(
                    not column.nullable and frame[column.name].isna().any()
                    for column in self.feature_signature
                )
            ):
                raise ValueError("compatible_batch_features_required")
            return metadata.model_copy(
                update={"columns": list(self.feature_signature)}
            ).with_handle(frame)
        except FrameworkError:
            raise
        except MemoryError as cause:
            raise FrameworkError("RESOURCE_LIMIT", path="model.features") from cause
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.features") from cause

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
