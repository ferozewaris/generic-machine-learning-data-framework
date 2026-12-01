"""Native typed Polars CSV I/O with explicit framing and atomic local publication."""

import csv
from datetime import time

from pydantic import ValidationError

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import POLARS_LOCAL
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.csv_options import CSVOptions, CSVWriteOptions, validate_framing
from gmldf.data_io.csv_values import read_rows, render_value
from gmldf.data_io.local_paths import local_path
from gmldf.data_io.local_publish import publish

READ = Capability(
    id="polars_csv_read",
    operation="read",
    engine="polars",
    profile="local",
    connector="csv",
    format="csv",
    status="verified",
    dependencies=POLARS_LOCAL,
    install_extra="polars",
)
TYPES = {"string", "int64", "float64", "boolean", "date", "timestamp"}


class PolarsCSVReader:
    capabilities = (READ,)

    def _prepare(self, source, context):
        prefix = f"sources.{source.id}"
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="polars",
                profile="local",
                connector=source.connector,
                format=source.format or "csv",
            ),
            allowed=context.allowed_capabilities,
            path=f"{prefix}.connector",
        )
        try:
            options = CSVOptions.model_validate(source.options)
        except ValidationError as cause:
            raise ConfigError(f"{prefix}.options", "invalid_csv_options") from cause
        validate_framing(options.encoding, options.delimiter, prefix)
        if not source.columns or any(
            not name or dtype not in TYPES for name, dtype in source.columns.items()
        ):
            raise ConfigError(f"{prefix}.columns", "explicit_supported_types_required")
        dates = {name for name, dtype in source.columns.items() if dtype in {"date", "timestamp"}}
        if set(options.date_formats) != dates:
            raise ConfigError(f"{prefix}.options.date_formats", "date_formats_required")
        return options, local_path(source.location, prefix)

    def validate(self, source, context):
        self._prepare(source, context)

    def read(self, source, context):
        options, path = self._prepare(source, context)
        import polars as pl

        try:
            header, rows = read_rows(path, source.columns, options)
            frame = pl.DataFrame(rows, schema={name: pl.String for name in header}, orient="row")
            for name in header:
                values, dtype = frame[name], source.columns[name]
                if dtype in {"int64", "float64"}:
                    values = values.str.replace_all(options.decimal, ".", literal=True).cast(
                        pl.Int64 if dtype == "int64" else pl.Float64, strict=True
                    )
                    if not values.drop_nulls().is_finite().all():
                        raise ValueError("finite_numbers_required")
                elif dtype == "boolean":
                    if not values.drop_nulls().is_in(["true", "false"]).all():
                        raise ValueError("explicit_boolean_values_required")
                    values = values.eq("true")
                elif dtype in {"date", "timestamp"}:
                    values = values.str.to_datetime(
                        format=options.date_formats[name],
                        time_zone="UTC" if options.utc else None,
                        strict=True,
                        exact=True,
                    )
                    if dtype == "date":
                        if any(
                            value.time().replace(tzinfo=None) != time()
                            for value in values.drop_nulls().to_list()
                        ):
                            raise ValueError("midnight_date_required")
                        values = values.dt.date()
                if values.null_count() != frame[name].null_count():
                    raise ValueError("no_hidden_nulls_required")
                frame = frame.with_columns(values)
            return DatasetRef(
                id=source.id,
                engine="polars",
                materialization="memory",
                columns=[ColumnSpec(name=name, dtype=source.columns[name]) for name in header],
                source_uri=path.resolve().as_uri(),
                row_count=frame.height,
            ).with_handle(frame)
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"sources.{source.id}") from cause


class PolarsCSVWriter:
    capabilities = tuple(
        READ.model_copy(
            update={"id": f"polars_csv_write_{suffix}", "operation": "write", "mode": mode}
        )
        for suffix, mode in (("new", "error_if_exists"), ("overwrite", "overwrite"))
    )

    def _prepare(self, sink, context):
        prefix = f"outputs.{sink.id}"
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="polars",
                profile="local",
                connector=sink.connector,
                format=sink.format or "csv",
                mode=sink.mode,
            ),
            allowed=context.allowed_capabilities,
            path=f"{prefix}.mode",
        )
        try:
            options = CSVWriteOptions.model_validate(sink.options)
        except ValidationError as cause:
            raise ConfigError(f"{prefix}.options", "invalid_csv_options") from cause
        validate_framing(options.encoding, options.delimiter, prefix)
        return options, local_path(sink.location, prefix)

    def validate(self, sink, context):
        self._prepare(sink, context)

    def write(self, dataset, sink, context):
        options, path = self._prepare(sink, context)
        if dataset.engine != "polars":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        if not dataset.columns or any(column.dtype not in TYPES for column in dataset.columns):
            raise ConfigError(f"outputs.{sink.id}.columns", "explicit_supported_types_required")
        dates = {column.name for column in dataset.columns if column.dtype in {"date", "timestamp"}}
        if set(options.date_formats) != dates:
            raise ConfigError(f"outputs.{sink.id}.options.date_formats", "date_formats_required")
        import polars as pl

        frame = dataset.handle
        if not isinstance(frame, pl.DataFrame) or frame.columns != [
            column.name for column in dataset.columns
        ]:
            raise FrameworkError("DATA_INVALID", path="dataset.columns")
        try:
            rendered = [
                [
                    render_value(value, column, options)
                    for value, column in zip(row, dataset.columns, strict=True)
                ]
                for row in frame.iter_rows()
            ]
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.columns") from cause

        def write(staged):
            with staged.open("w", encoding=options.encoding, newline="") as stream:
                writer = csv.writer(stream, delimiter=options.delimiter, lineterminator="\n")
                writer.writerow(frame.columns)
                writer.writerows(rendered)

        return publish(
            path, output_id=sink.id, mode=sink.mode, row_count=frame.height, writer=write
        )
