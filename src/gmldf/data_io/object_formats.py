"""Compose authorized object transfers with codecs on private, bounded staging."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from gmldf.core.capabilities import Capability
from gmldf.core.config import ConfigError, SourceSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import WriteReceipt
from gmldf.data_io.object_store import (
    ObjectCancelled,
    ObjectPublishFailure,
    check_context,
    connect_store,
    download_object,
    publish_object,
    read_options,
    write_options,
)


def _codec(format, *, write=False):
    if format == "csv":
        from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter

        return PandasCSVWriter() if write else PandasCSVReader()
    if format == "parquet":
        from gmldf.data_io.parquet import PandasParquetReader, PandasParquetWriter

        return PandasParquetWriter() if write else PandasParquetReader()
    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="object.format")


def object_capabilities(semantics, operation, dependencies, *, install_extra, status="planned"):
    result = []
    for format in ("csv", "parquet"):
        codec = _codec(format, write=operation == "write")
        modes = (
            [None]
            if operation == "read"
            else (
                (["error_if_exists"] if semantics.create_if_absent else [])
                + (["overwrite"] if semantics.overwrite_condition is not None else [])
            )
        )
        for mode in modes:
            result.append(
                Capability(
                    id=f"pandas_{semantics.connector}_{format}_{operation}"
                    + (f"_{mode}" if mode else ""),
                    operation=operation,
                    engine="pandas",
                    profile="local",
                    connector=semantics.connector,
                    format=format,
                    mode=mode,
                    status=status,
                    dependencies={**codec.capabilities[0].dependencies, **dependencies},
                    install_extra=install_extra,
                )
            )
    return tuple(result)


def _private_context(context, codec):
    # Connector authorization includes this codec's access to its owned staging file.
    return context.model_copy(
        update={
            "allowed_capabilities": list(
                dict.fromkeys(
                    [*context.allowed_capabilities, *[cap.id for cap in codec.capabilities]]
                )
            ),
            "engine_session": None,
            "credential_resolver": None,
            "artifact_saver": None,
            "event_recorder": None,
        }
    )


def _private_spec(spec, options, path):
    values = {
        "connector": spec.format,
        "location": path.as_uri(),
        "connection": None,
        "table": None,
        "options": options.format_options,
    }
    if isinstance(spec, SourceSpec):
        values["query"] = None
    else:
        values["mode"] = "error_if_exists"
    return spec.model_copy(update=values)


def _validate_format(spec, context, options):
    codec = _codec(spec.format, write=not isinstance(spec, SourceSpec))
    placeholder = Path("/__gmldf_private_staging__") / f"payload.{spec.format}"
    try:
        codec.validate(_private_spec(spec, options, placeholder), _private_context(context, codec))
    except ConfigError as cause:
        prefix = ("sources" if isinstance(spec, SourceSpec) else "outputs") + f".{spec.id}.options"
        path = cause.path.replace(prefix, prefix + ".format_options", 1)
        raise ConfigError(path, cause.reason) from cause
    return codec


def validate_read_format(source, context, semantics):
    _, options = read_options(source, semantics)
    _validate_format(source, context, options)
    return options


def validate_write_format(sink, context, semantics):
    _, options = write_options(sink, semantics)
    _validate_format(sink, context, options)
    return options


def _row_limit(path, source, options, context):
    try:
        if source.format == "csv":
            from gmldf.data_io.csv_options import CSVOptions

            framing = CSVOptions.model_validate(options.format_options)
            with path.open(encoding=framing.encoding, newline="") as stream:
                rows = csv.reader(stream, delimiter=framing.delimiter, strict=True)
                next(rows, None)
                for count, _ in enumerate(rows, start=1):
                    check_context(context)
                    if count > options.max_rows:
                        raise FrameworkError("RESOURCE_LIMIT", path="object.max_rows")
        else:
            import pyarrow.parquet as pq

            with path.open("rb") as stream:
                if pq.ParquetFile(stream).metadata.num_rows > options.max_rows:
                    raise FrameworkError("RESOURCE_LIMIT", path="object.max_rows")
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="object.format") from cause


def read_object_frame(factory, connection, source, context, semantics):
    options = validate_read_format(source, context, semantics)
    check_context(context)
    store = connect_store(factory, connection, context, timeout_seconds=options.timeout_seconds)
    try:
        with TemporaryDirectory(prefix="gmldf-object-") as directory:
            path = Path(directory) / f"payload.{source.format}"
            snapshot = download_object(store, source, path, context)
            _row_limit(path, source, options, context)
            codec = _codec(source.format)
            result = codec.read(
                _private_spec(source, options, path), _private_context(context, codec)
            )
            if result.row_count is None or result.row_count > options.max_rows:
                raise FrameworkError("RESOURCE_LIMIT", path="object.max_rows")
            check_context(context)
            return result.model_copy(
                update={"source_uri": snapshot.uri, "source_version": snapshot.source_version}
            )
    finally:
        store.close()


def write_object_frame(factory, connection, dataset, sink, context, semantics):
    uri, options = write_options(sink, semantics)
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=uri,
        mode=sink.mode,
        commit_status="not_committed",
        retry_safety="never",
        source_version=dataset.source_version,
    )
    try:
        check_context(context)
        codec = _validate_format(sink, context, options)
        import pandas as pd

        if dataset.engine != "pandas" or not isinstance(dataset.handle, pd.DataFrame):
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
        rows = len(dataset.handle)
        if rows > options.max_rows:
            raise FrameworkError("RESOURCE_LIMIT", path="object.max_rows")
        if dataset.row_count is not None and dataset.row_count != rows:
            raise FrameworkError("DATA_INVALID", path="dataset.row_count")
        with TemporaryDirectory(prefix="gmldf-object-") as directory:
            path = Path(directory) / f"payload.{sink.format}"
            codec.write(
                dataset, _private_spec(sink, options, path), _private_context(context, codec)
            )
            if path.stat().st_size > options.max_bytes:
                raise FrameworkError("RESOURCE_LIMIT", path="object.max_bytes")
            store = connect_store(
                factory, connection, context, timeout_seconds=options.timeout_seconds
            )
            try:
                try:
                    receipt = publish_object(
                        store,
                        path,
                        sink,
                        context,
                        row_count=rows,
                        source_version=dataset.source_version,
                    )
                except ObjectPublishFailure as cause:
                    receipt = cause.receipt
                    raise
            finally:
                store.close()
        return receipt
    except (ObjectCancelled, ObjectPublishFailure):
        raise
    except Exception as cause:
        raise ObjectPublishFailure(receipt, public_error(cause)) from cause
