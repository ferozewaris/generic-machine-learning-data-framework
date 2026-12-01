"""Explicit bounded local materialization; no distributed collection or engine fallback."""

from pydantic import ValidationError

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, TransferSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.events import RunEvents
from gmldf.core.runtime_profiles import PANDAS_LOCAL, POLARS_LOCAL
from gmldf.core.types import DatasetRef, RunContext


class LocalTransfer:
    capabilities = (
        Capability(
            id="polars_to_pandas",
            operation="transfer",
            engine="polars",
            target_engine="pandas",
            profile="local",
            status="verified",
            install_extra="transfer",
            dependencies={**PANDAS_LOCAL, **POLARS_LOCAL, "pyarrow": "26.0.1"},
        ),
    )

    def validate(self, spec: TransferSpec, context: RunContext) -> None:
        try:
            spec = TransferSpec.model_validate(spec.model_dump())
        except (AttributeError, ValueError, ValidationError) as cause:
            raise ConfigError("ml.input_transfer", "valid_transfer_spec_required") from cause
        if not spec.enabled or any(
            getattr(spec, name) is None
            for name in ("source_engine", "target_engine", "max_rows", "max_bytes")
        ):
            raise ConfigError("ml.input_transfer", "explicit_bounded_transfer_required")
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="transfer",
                engine=spec.source_engine,
                target_engine=spec.target_engine,
                profile="local",
            ),
            allowed=context.allowed_capabilities,
            path="ml.input_transfer",
        )

    def transfer(self, dataset: DatasetRef, spec: TransferSpec, context: RunContext) -> DatasetRef:
        self.validate(spec, context)
        if dataset.engine != spec.source_engine or dataset.materialization != "memory":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        import pandas as pd
        import polars as pl
        import pyarrow as pa

        frame = dataset.handle
        types = {
            "string": pl.String,
            "int64": pl.Int64,
            "float64": pl.Float64,
            "boolean": pl.Boolean,
            "date": pl.Date,
        }
        if not isinstance(frame, pl.DataFrame) or frame.columns != [
            c.name for c in dataset.columns
        ]:
            raise FrameworkError("DATA_INVALID", path="dataset.handle")
        for field in dataset.columns:
            actual = frame.schema[field.name]
            if not (
                actual == types.get(field.dtype)
                or field.dtype == "timestamp"
                and isinstance(actual, pl.Datetime)
            ):
                raise FrameworkError("DATA_INVALID", path="dataset.columns")
        if dataset.row_count is not None and dataset.row_count != frame.height:
            raise FrameworkError("DATA_INVALID", path="dataset.row_count")
        if frame.height > spec.max_rows or frame.estimated_size() > spec.max_bytes:
            raise FrameworkError("RESOURCE_LIMIT", path="ml.input_transfer")
        try:
            table = frame.to_arrow()
            if table.nbytes > spec.max_bytes:
                raise FrameworkError("RESOURCE_LIMIT", path="ml.input_transfer")
            mapping = {
                pa.int64(): pd.Int64Dtype(),
                pa.float64(): pd.Float64Dtype(),
                pa.bool_(): pd.BooleanDtype(),
                pa.string(): pd.StringDtype(storage="python"),
                pa.large_string(): pd.StringDtype(storage="python"),
            }
            result = table.to_pandas(types_mapper=mapping.get)
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="ml.input_transfer") from cause
        RunEvents(context, engine="pandas", profile="local").emit(
            "materialization", "succeeded", dataset_versions={dataset.id: dataset.source_version}
        )
        return dataset.model_copy(
            update={"engine": "pandas", "materialization": "memory", "row_count": len(result)}
        ).with_handle(result)
