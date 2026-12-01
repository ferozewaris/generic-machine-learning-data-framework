"""Local POSIX Delta batch I/O with an explicitly supplied, compatible Spark session."""

import hashlib
import json
from contextlib import contextmanager
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import Field

from gmldf.core.capabilities import Capability
from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import local_path
from gmldf.core.secrets import public_error
from gmldf.core.types import DatasetRef, WriteReceipt
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.object_store import check_context
from gmldf.data_io.spark_frames import PHYSICAL_TYPES, native_columns
from gmldf.data_io.sql import quote_identifier

DEPENDENCIES = {
    "pyspark": "4.2.0",
    "py4j": "0.10.9.9",
    "delta-spark": "4.4.1",
    "importlib-metadata": "8.7.1",
    "zipp": "4.1.2",
}


class ReadOptions(Spec):
    version: Annotated[int, Field(ge=0, le=2**63 - 1)]


def table_path(spec, *, path):
    if (
        spec.connector != "delta"
        or spec.format not in {None, "delta"}
        or spec.table is not None
        or spec.connection is not None
    ):
        raise ConfigError(path, "local_delta_location_required")
    uri = urlsplit(spec.location or "")
    if uri.scheme != "file" or uri.netloc or uri.query or uri.fragment:
        raise ConfigError(path, "absolute_local_file_uri_required")
    selected = local_path(spec.location, path)
    if not selected.is_absolute() or any(
        part.is_symlink() for part in (selected, *selected.parents)
    ):
        raise ConfigError(path, "absolute_non_symlink_local_path_required")
    return selected


def supplied_session(context):
    from importlib.metadata import version

    from pyspark.sql import SparkSession

    check_context(context)
    session = context.engine_session
    if (
        not isinstance(session, SparkSession)
        or session.version != DEPENDENCIES["pyspark"]
        or version("delta-spark") != DEPENDENCIES["delta-spark"]
    ):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="context.delta_session")
    return session


def table_id(native):
    metadata = native.detail().first().asDict()
    if metadata.get("format") != "delta":
        raise FrameworkError("DATA_INVALID", path="delta.table_metadata")
    return str(UUID(metadata["id"]))


def validate_source(source):
    selected = table_path(source, path=f"sources.{source.id}")
    if (
        source.query is not None
        or not source.columns
        or any("." in name for name in source.columns)
    ):
        raise ConfigError(f"sources.{source.id}", "explicit_native_columns_required")
    if any(dtype not in PHYSICAL_TYPES for dtype in source.columns.values()):
        raise ConfigError(f"sources.{source.id}.columns", "supported_spark_types_required")
    try:
        options = ReadOptions.model_validate(source.options)
        names = [quote_identifier(name, "databricks") for name in source.columns]
    except (TypeError, ValueError) as cause:
        raise ConfigError(f"sources.{source.id}", "explicit_delta_version_required") from cause
    return selected, options, names


def read_delta(source, context):
    from delta.tables import DeltaTable

    selected, options, names = validate_source(source)
    session = supplied_session(context)
    try:
        identifier = table_id(DeltaTable.forPath(session, str(selected)))
        frame = (
            session.read.format("delta")
            .option("versionAsOf", options.version)
            .load(str(selected))
            .select(*names)
        )
        columns = native_columns(frame, source.columns, path=f"sources.{source.id}.columns")
        check_context(context)
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path=f"sources.{source.id}") from cause
    return DatasetRef(
        id=source.id,
        engine="spark",
        materialization="table",
        columns=columns,
        source_uri=selected.as_uri(),
        source_version=json.dumps(
            {"table_id": identifier, "version": options.version, "consistency": "version"},
            sort_keys=True,
            separators=(",", ":"),
        ),
    ).with_handle(frame)


class ExistingWriteOptions(Spec):
    expected_table_id: str
    max_rows: Annotated[int, Field(ge=1, le=10000)]
    max_bytes: Annotated[int, Field(ge=1, le=10 * 1024**2)]


class UpsertOptions(ExistingWriteOptions):
    keys: Annotated[list[str], Field(min_length=1, max_length=16)]
    duplicate_keys: Literal["error"]


def validate_sink(sink):
    selected = table_path(sink, path=f"outputs.{sink.id}")
    if sink.mode == "error_if_exists":
        if sink.options:
            raise ConfigError(f"outputs.{sink.id}.options", "no_create_options_supported")
        return selected, None
    try:
        model = UpsertOptions if sink.mode == "upsert" else ExistingWriteOptions
        options = model.model_validate(sink.options)
        UUID(options.expected_table_id)
        if isinstance(options, UpsertOptions):
            if len(set(options.keys)) != len(options.keys):
                raise ValueError("unique_keys_required")
            for name in options.keys:
                if "." in name:
                    raise ValueError("single_column_key_required")
                quote_identifier(name, "databricks")
    except (TypeError, ValueError) as cause:
        raise ConfigError(
            f"outputs.{sink.id}.options", "bounded_existing_delta_table_required"
        ) from cause
    return selected, options


@contextmanager
def bounded_batch(frame, options):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F

    cached = frame.limit(options.max_rows + 1).persist(StorageLevel.DISK_ONLY)
    try:
        encoded = F.to_json(
            F.struct(*[F.col(quote_identifier(name, "databricks")) for name in frame.columns]),
            options={
                "ignoreNullFields": "false",
                "timeZone": "UTC",
                "timestampFormat": "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX",
            },
        )
        digests = cached.select(
            F.sha2(encoded, 256).alias("digest"), F.length(F.encode(encoded, "UTF-8")).alias("size")
        )
        counts = digests.agg(F.count("*").alias("rows"), F.sum("size").alias("bytes")).first()
        if counts.rows > options.max_rows or (counts.bytes or 0) > options.max_bytes:
            raise FrameworkError("RESOURCE_LIMIT", path="delta.batch")
        digest = (
            digests.agg(
                F.sha2(F.concat_ws("", F.sort_array(F.collect_list("digest"))), 256).alias("digest")
            )
            .first()
            .digest
        )
        yield cached, digest
    finally:
        cached.unpersist()


def matching_commit(native, key, fingerprint):
    from pyspark.sql import functions as F

    commits = (
        native.history()
        .where(F.get_json_object(F.col("userMetadata"), "$.key") == F.lit(key))
        .select("version", "operationMetrics", "userMetadata")
        .limit(2)
        .collect()
    )
    if not commits:
        return None
    if len(commits) != 1:
        raise FrameworkError("DATA_INVALID", path="delta.transaction_history")
    commit = commits[0].asDict()
    if json.loads(commit["userMetadata"]).get("fingerprint") != fingerprint:
        raise ConfigError("outputs.delta.identity", "changed_payload_or_config_replay")
    return commit


def confirmed_receipt(receipt, native, commit):
    version = commit["version"]
    if type(version) is not int or version < 0:
        raise FrameworkError("DATA_INVALID", path="delta.commit_metadata")
    metrics = commit.get("operationMetrics") or {}
    if receipt.mode == "upsert":
        counts = [metrics.get(name) for name in ("numTargetRowsInserted", "numTargetRowsUpdated")]
        count = (
            sum(int(value) for value in counts)
            if all(value is not None for value in counts)
            else None
        )
    else:
        count = metrics.get("numOutputRows")
    return receipt.model_copy(
        update={
            "commit_status": "committed",
            "commit_id": json.dumps(
                {"table_id": table_id(native), "version": version},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "row_count": int(count) if count is not None else None,
        }
    )


def merge_batch(native, frame, options, marker, key, session, selected):
    from functools import reduce
    from operator import and_, or_

    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    if not set(options.keys) <= set(frame.columns):
        raise ConfigError("outputs.delta.keys", "existing_key_columns_required")
    for current in (frame, native.toDF()):
        missing = reduce(
            or_, (F.col(quote_identifier(name, "databricks")).isNull() for name in options.keys)
        )
        if (
            current.where(missing).limit(1).count()
            or current.select(
                F.struct(
                    *[F.col(quote_identifier(name, "databricks")) for name in options.keys]
                ).alias("key")
            )
            .groupBy("key")
            .count()
            .where(F.col("count") > 1)
            .limit(1)
            .count()
        ):
            raise FrameworkError("DATA_INVALID", path="outputs.delta.keys")
    private = session.newSession()
    private.conf.set("spark.databricks.delta.commitInfo.userMetadata", marker)
    private.conf.set("spark.databricks.delta.write.txnAppId", "gmldf:" + key)
    private.conf.set("spark.databricks.delta.write.txnVersion", "0")
    target = DeltaTable.forPath(private, str(selected)).alias("target")
    condition = reduce(
        and_,
        (
            F.col("target." + quote_identifier(name, "databricks"))
            == F.col("source." + quote_identifier(name, "databricks"))
            for name in options.keys
        ),
    )
    return (
        target.merge(frame.alias("source"), condition)
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
    )


def write_existing(dataset, sink, context, selected, session, options, receipt):
    from delta.tables import DeltaTable

    try:
        native = DeltaTable.forPath(session, str(selected))
        identifier = table_id(native)
        if str(UUID(options.expected_table_id)) != identifier:
            raise ConfigError("outputs.delta.table_id", "expected_existing_table_required")
        properties = native.detail().first().asDict().get("properties", {})
        if "delta.setTransactionRetentionDuration" in properties:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="delta.transaction_retention")
        declared = {column.name: column.dtype for column in dataset.columns}
        native_columns(native.toDF(), declared, path="delta.target_schema")
        with bounded_batch(dataset.handle, options) as (frame, digest):
            payload = json.dumps(
                {
                    "schema": [c.model_dump() for c in dataset.columns],
                    "digest": digest,
                    "mode": sink.mode,
                    "options": options.model_dump(),
                    "config": context.identity.config_digest,
                    "table_id": identifier,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            fingerprint = hashlib.sha256(payload.encode()).hexdigest()
            key = hashlib.sha256((context.identity.run_id + ":" + sink.id).encode()).hexdigest()
            commit = matching_commit(native, key, fingerprint)
            if commit is not None:
                receipt = confirmed_receipt(receipt, native, commit)
                return receipt
            marker = json.dumps(
                {"key": key, "fingerprint": fingerprint}, sort_keys=True, separators=(",", ":")
            )
            check_context(context)
            merge = (
                merge_batch(native, frame, options, marker, key, session, selected)
                if sink.mode == "upsert"
                else None
            )
            receipt = receipt.model_copy(update={"commit_status": "unknown"})
            if merge is not None:
                merge.execute().limit(2).collect()
            else:
                frame.write.format("delta").mode(sink.mode).option("userMetadata", marker).option(
                    "txnAppId", "gmldf:" + key
                ).option("txnVersion", 0).save(str(selected))
            check_context(context)
            commit = matching_commit(native, key, fingerprint)
            if commit is None:
                raise FrameworkError("OUTPUT_INCOMPLETE", path="delta.transaction_history")
            receipt = confirmed_receipt(receipt, native, commit)
            return receipt

    except Exception as cause:
        if isinstance(cause, ConfigError):
            receipt = receipt.model_copy(update={"commit_status": "not_committed"})
        failure = WriteFailure(receipt)
        FrameworkError.__init__(
            failure,
            public_error(cause).code,
            path=f"outputs.{sink.id}",
            retry_safety=receipt.retry_safety,
        )
        raise failure from cause


def write_delta(dataset, sink, context):
    from delta.tables import DeltaTable

    selected, options = validate_sink(sink)
    session = supplied_session(context)
    frame = dataset.handle
    if dataset.engine != "spark" or getattr(frame, "sparkSession", None) is not session:
        raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.dataset")
    columns = native_columns(
        frame, {c.name: c.dtype for c in dataset.columns}, path=f"outputs.{sink.id}.columns"
    )
    if any(
        actual.nullable and not declared.nullable
        for actual, declared in zip(columns, dataset.columns, strict=True)
    ):
        raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.columns")
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=selected.as_uri(),
        mode=sink.mode,
        commit_status="not_committed",
        source_version=dataset.source_version,
    )
    marker = uuid4().hex
    try:
        check_context(context)
        if options is not None:
            return write_existing(dataset, sink, context, selected, session, options, receipt)
        receipt = receipt.model_copy(update={"commit_status": "unknown"})
        frame.write.format("delta").mode("errorifexists").option("userMetadata", marker).save(
            str(selected)
        )
        receipt = receipt.model_copy(update={"commit_status": "committed"})
        check_context(context)
        native = DeltaTable.forPath(session, str(selected))
        identifier = table_id(native)
        commits = (
            native.history()
            .where(f"userMetadata = '{marker}'")
            .select("version", "operationMetrics")
            .limit(2)
            .collect()
        )
        if len(commits) != 1:
            raise FrameworkError("DATA_INVALID", path="delta.commit_metadata")
        commit = commits[0].asDict()
        if type(commit["version"]) is not int or commit["version"] < 0:
            raise FrameworkError("DATA_INVALID", path="delta.commit_metadata")
        count = (commit.get("operationMetrics") or {}).get("numOutputRows")
        return receipt.model_copy(
            update={
                "commit_id": json.dumps(
                    {"table_id": identifier, "version": commit["version"]},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "row_count": int(count) if count is not None else None,
            }
        )
    except WriteFailure:
        raise
    except Exception as cause:
        failure = WriteFailure(receipt)
        FrameworkError.__init__(
            failure,
            public_error(cause).code,
            path=f"outputs.{sink.id}",
            retry_safety=receipt.retry_safety,
        )
        raise failure from cause


class DeltaReader:
    capabilities = (
        Capability(
            id="spark_delta_read_local",
            operation="read",
            engine="spark",
            profile="local",
            connector="delta",
            format="delta",
            status="verified",
            install_extra="delta",
            dependencies=DEPENDENCIES,
        ),
    )

    def validate(self, source, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="read",
                engine="spark",
                profile="local",
                connector=source.connector,
                format=source.format or "delta",
            ),
            allowed=context.allowed_capabilities,
            path=f"sources.{source.id}.connector",
        )
        validate_source(source)
        supplied_session(context)

    def read(self, source, context):
        self.validate(source, context)
        return read_delta(source, context)


class DeltaWriter:
    capabilities = tuple(
        Capability(
            id=f"spark_delta_{mode}_local",
            operation="write",
            engine="spark",
            profile="local",
            connector="delta",
            format="delta",
            mode=mode,
            status="verified",
            install_extra="delta",
            dependencies=DEPENDENCIES,
        )
        for mode in ("error_if_exists", "append", "overwrite", "upsert")
    )

    def validate(self, sink, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="spark",
                profile="local",
                connector=sink.connector,
                format=sink.format or "delta",
                mode=sink.mode,
            ),
            allowed=context.allowed_capabilities,
            path=f"outputs.{sink.id}.connector",
        )
        validate_sink(sink)
        supplied_session(context)

    def write(self, dataset, sink, context):
        self.validate(sink, context)
        return write_delta(dataset, sink, context)
