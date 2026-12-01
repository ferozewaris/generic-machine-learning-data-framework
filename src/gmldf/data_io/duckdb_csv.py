"""Native DuckDB CSV batches, bound array parameters, and atomic result files."""

import csv
import math
import re
from datetime import datetime, time, timezone

from pydantic import ValidationError

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import DUCKDB_LOCAL
from gmldf.core.types import ColumnSpec, DatasetRef
from gmldf.data_io.csv_options import CSVOptions, CSVWriteOptions, validate_framing
from gmldf.data_io.csv_values import read_rows, render_value
from gmldf.data_io.local_paths import local_path
from gmldf.data_io.local_publish import publish

READ = Capability(
    id="duckdb_csv_read",
    operation="read",
    engine="duckdb",
    profile="local",
    connector="csv",
    format="csv",
    status="verified",
    dependencies=DUCKDB_LOCAL,
    install_extra="duckdb",
)
TYPES = {"string", "int64", "float64", "boolean", "date", "timestamp"}


def connection(context):
    import duckdb

    if not isinstance(context.engine_session, duckdb.DuckDBPyConnection):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.engine_session")
    return context.engine_session


def parse_value(value, dtype, name, options):
    if value is None or dtype == "string":
        return value
    value = value.replace(options.decimal, ".") if dtype in {"int64", "float64"} else value
    if dtype == "int64":
        if re.fullmatch(r"[+-]?[0-9]+", value) is None:
            raise ValueError("integer_text_required")
        result = int(value)
        if not -(2**63) <= result <= 2**63 - 1:
            raise ValueError("int64_required")
        return result
    if dtype == "float64":
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("finite_float_required")
        return result
    if dtype == "boolean":
        return {"true": True, "false": False}[value]
    result = datetime.strptime(value, options.date_formats[name])
    if options.utc:
        result = (
            result.replace(tzinfo=timezone.utc)
            if result.tzinfo is None
            else result.astimezone(timezone.utc)
        )
    if dtype == "date":
        if result.time().replace(tzinfo=None) != time():
            raise ValueError("midnight_date_required")
        return result.date()
    return result


class DuckDBCSVReader:
    capabilities = (READ,)

    def _prepare(self, source, context):
        prefix = f"sources.{source.id}"
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="duckdb",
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
        if set(options.date_formats) != {
            name for name, dtype in source.columns.items() if dtype in {"date", "timestamp"}
        }:
            raise ConfigError(f"{prefix}.options.date_formats", "date_formats_required")
        if context.engine_session is not None:
            connection(context)
        return options, local_path(source.location, prefix)

    def validate(self, source, context):
        self._prepare(source, context)

    def read(self, source, context):
        options, path = self._prepare(source, context)
        session = connection(context)
        try:
            header, rows = read_rows(path, source.columns, options)
            expressions, parameters = [], []
            for index, name in enumerate(header):
                dtype = source.columns[name]
                values = [parse_value(row[index], dtype, name, options) for row in rows]
                native = {
                    "string": "VARCHAR",
                    "int64": "BIGINT",
                    "float64": "DOUBLE",
                    "boolean": "BOOLEAN",
                    "date": "DATE",
                    "timestamp": "TIMESTAMP",
                }[dtype]
                if dtype == "timestamp" and (
                    options.utc
                    or any(value is not None and value.tzinfo is not None for value in values)
                ):
                    native = "TIMESTAMPTZ"
                quoted = '"' + name.replace('"', '""') + '"'
                expressions.append(f"unnest(?::{native}[]) AS {quoted}")
                parameters.append(values)
            frame = session.sql("SELECT " + ",".join(expressions), params=parameters).materialize()
            return DatasetRef(
                id=source.id,
                engine="duckdb",
                materialization="memory",
                columns=[ColumnSpec(name=name, dtype=source.columns[name]) for name in header],
                source_uri=path.resolve().as_uri(),
                row_count=frame.shape[0],
            ).with_handle(frame)
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"sources.{source.id}") from cause


class DuckDBCSVWriter:
    capabilities = tuple(
        READ.model_copy(
            update={"id": f"duckdb_csv_write_{suffix}", "operation": "write", "mode": mode}
        )
        for suffix, mode in (("new", "error_if_exists"), ("overwrite", "overwrite"))
    )

    def _prepare(self, sink, context):
        prefix = f"outputs.{sink.id}"
        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="duckdb",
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
        if context.engine_session is not None:
            connection(context)
        return options, local_path(sink.location, prefix)

    def validate(self, sink, context):
        self._prepare(sink, context)

    def write(self, dataset, sink, context):
        options, path = self._prepare(sink, context)
        if dataset.engine != "duckdb":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        if not dataset.columns or any(column.dtype not in TYPES for column in dataset.columns):
            raise ConfigError(f"outputs.{sink.id}.columns", "explicit_supported_types_required")
        if set(options.date_formats) != {
            column.name for column in dataset.columns if column.dtype in {"date", "timestamp"}
        }:
            raise ConfigError(f"outputs.{sink.id}.options.date_formats", "date_formats_required")
        import duckdb

        frame = dataset.handle
        if not isinstance(frame, duckdb.DuckDBPyRelation) or frame.columns != [
            column.name for column in dataset.columns
        ]:
            raise FrameworkError("DATA_INVALID", path="dataset.columns")
        try:
            frame = frame.materialize()
            rendered = []
            for row in frame.iter_rows():
                values = []
                for value, column in zip(row, dataset.columns, strict=True):
                    if (
                        column.dtype == "timestamp"
                        and isinstance(value, datetime)
                        and value.tzinfo is not None
                    ):
                        value = value.astimezone(timezone.utc)
                    values.append(render_value(value, column, options))
                rendered.append(values)
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.columns") from cause

        def write(staged):
            with staged.open("w", encoding=options.encoding, newline="") as stream:
                writer = csv.writer(stream, delimiter=options.delimiter, lineterminator="\n")
                writer.writerow(frame.columns)
                writer.writerows(rendered)

        return publish(
            path, output_id=sink.id, mode=sink.mode, row_count=frame.shape[0], writer=write
        )
