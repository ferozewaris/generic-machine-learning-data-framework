"""Native Polars row operations under the portable operation contract."""

from collections.abc import Sequence

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext
from gmldf.processing.params import (
    CastParams,
    FillParams,
    FilterParams,
    RenameParams,
    SelectParams,
    SortParams,
    prepare_step,
    validate_constant,
)

DEPENDENCIES = {"polars": "2.1.0", "polars-runtime-32": "2.1.0"}
ROWS = ("select", "rename", "cast", "filter", "fill", "sort")


class PolarsEngine:
    capabilities = tuple(
        Capability(
            id=f"polars_{name}",
            operation=name,
            engine="polars",
            profile="local",
            status="verified",
            dependencies=DEPENDENCIES,
            install_extra="polars",
        )
        for name in ROWS
    )

    def _prepare_step(self, step, context):
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(operation=step.operation, engine="polars", profile="local"),
            allowed=context.allowed_capabilities,
            path=f"steps.{step.id}.operation",
        )
        return prepare_step(step)

    def validate_step(self, step: StepSpec, context: RunContext) -> None:
        self._prepare_step(step, context)

    def transform(
        self, dataset: DatasetRef, steps: Sequence[StepSpec], context: RunContext
    ) -> DatasetRef:
        if dataset.engine != "polars":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        prepared, current = [], dataset.id
        for step in steps:
            params = self._prepare_step(step, context)
            if step.inputs != [current]:
                raise ConfigError(f"steps.{step.id}.inputs", "single_named_input_required")
            prepared.append((step, params))
            current = step.id
        if not prepared:
            return dataset
        import polars as pl

        frame = dataset.handle
        types = {column.name: column for column in dataset.columns}
        if not isinstance(frame, pl.DataFrame) or frame.columns != list(types):
            raise FrameworkError("DATA_INVALID", path="dataset.handle")
        for step, params in prepared:
            try:
                if isinstance(params, SelectParams):
                    frame = frame.select(params.columns)
                elif isinstance(params, RenameParams):
                    frame = frame.rename(params.columns, strict=True)
                    types = {
                        params.columns.get(name, name): column.model_copy(
                            update={"name": params.columns.get(name, name)}
                        )
                        for name, column in types.items()
                    }
                elif isinstance(params, FilterParams):
                    column = pl.col(params.column)
                    if params.operator == "is_null":
                        predicate = column.is_null()
                    elif params.operator == "is_not_null":
                        predicate = column.is_not_null()
                    else:
                        values = params.value if params.operator == "in" else [params.value]
                        for value in values:
                            validate_constant(types[params.column].dtype, value)
                        predicate = (
                            column.is_in(values)
                            if params.operator == "in"
                            else getattr(column, params.operator)(pl.lit(params.value))
                        )
                    frame = frame.filter(predicate)
                elif isinstance(params, FillParams):
                    for name, value in params.values.items():
                        validate_constant(types[name].dtype, value)
                    frame = frame.with_columns(
                        pl.col(name).fill_null(pl.lit(value, dtype=frame.schema[name]))
                        for name, value in params.values.items()
                    )
                elif isinstance(params, SortParams):
                    descending = (
                        [not value for value in params.ascending]
                        if isinstance(params.ascending, list)
                        else not params.ascending
                    )
                    frame = frame.sort(
                        params.by,
                        descending=descending,
                        nulls_last=params.nulls == "last",
                        maintain_order=True,
                    )
                elif isinstance(params, CastParams):
                    frame = cast_frame(frame, params)
                    types.update(
                        {
                            name: types[name].model_copy(update={"dtype": dtype})
                            for name, dtype in params.columns.items()
                        }
                    )
            except Exception as cause:
                raise FrameworkError("DATA_INVALID", path=f"steps.{step.id}.params") from cause
        return DatasetRef(
            id=current,
            engine="polars",
            materialization="memory",
            columns=[types[name] for name in frame.columns],
            row_count=frame.height,
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)


def cast_frame(frame, params):
    import polars as pl

    for name, dtype in params.columns.items():
        series = frame.get_column(name)
        if dtype in {"int64", "float64"}:
            if dtype == "int64" and series.dtype in {pl.Float32, pl.Float64}:
                values = series.drop_nulls()
                valid = (
                    values.is_finite()
                    & (values == values.floor())
                    & (values >= -(2**63))
                    & (values < 2**63)
                )
                if not valid.all():
                    raise ValueError("lossless_integer_cast_required")
            converted = series.cast(pl.Int64 if dtype == "int64" else pl.Float64, strict=True)
            if not converted.drop_nulls().is_finite().all():
                raise ValueError("finite_numeric_cast_required")
        elif dtype == "string":
            converted = series.cast(pl.String, strict=True)
        else:
            if series.dtype == pl.String:
                converted = series.str.to_datetime(
                    format=params.date_formats[name],
                    time_zone="UTC" if params.utc else None,
                    strict=True,
                    exact=True,
                )
            else:
                converted = series.cast(
                    pl.Datetime(time_zone="UTC" if params.utc else None), strict=True
                )
            if dtype == "date":
                from datetime import time

                if any(
                    value.time().replace(tzinfo=None) != time()
                    for value in converted.drop_nulls().to_list()
                ):
                    raise ValueError("midnight_date_required")
                converted = converted.dt.date()
        if converted.null_count() != series.null_count():
            raise ValueError("no_hidden_nulls_required")
        frame = frame.with_columns(converted)
    return frame
