"""Native Delta create-only publication in a caller-owned Databricks session."""

import json
import re
from uuid import uuid4

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.core.local_files import WriteFailure
from gmldf.core.secrets import public_error
from gmldf.core.types import WriteReceipt
from gmldf.data_io.databricks import delta_table_id, native_session, validate_connection
from gmldf.data_io.object_store import check_context
from gmldf.data_io.spark_frames import native_columns
from gmldf.data_io.sql import quote_identifier


def validate_sink(sink):
    if (
        sink.connector != "databricks"
        or sink.format != "delta"
        or sink.mode != "error_if_exists"
        or sink.location is not None
        or sink.options
        or not isinstance(sink.table, str)
        or len(sink.table.split(".")) != 3
    ):
        raise ConfigError(f"outputs.{sink.id}", "native_delta_create_only_required")
    return quote_identifier(sink.table, "databricks")


def write_native(connection, dataset, sink, context):
    table = validate_sink(sink)
    session, settings = native_session(connection, context)
    frame = dataset.handle
    if dataset.engine != "spark" or getattr(frame, "sparkSession", None) is not session:
        raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.dataset")
    columns = native_columns(
        frame,
        {column.name: column.dtype for column in dataset.columns},
        path=f"outputs.{sink.id}.columns",
    )
    if any(
        actual.nullable and not declared.nullable
        for actual, declared in zip(columns, dataset.columns, strict=True)
    ):
        raise FrameworkError("DATA_INVALID", path=f"outputs.{sink.id}.columns")
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=f"databricks://{settings.server_hostname}/" + "/".join(sink.table.split(".")),
        mode=sink.mode,
        commit_status="not_committed",
        source_version=dataset.source_version,
    )
    marker = uuid4().hex
    try:
        check_context(context)
        receipt = receipt.model_copy(update={"commit_status": "unknown"})
        frame.write.format("delta").mode("errorifexists").option(
            "userMetadata", marker
        ).saveAsTable(table)
        # Preserve the acknowledged commit even if subsequent metadata access fails.
        receipt = receipt.model_copy(update={"commit_status": "committed"})
        check_context(context)
        detail = session.sql("DESCRIBE DETAIL " + table).first()
        metadata = detail.asDict() if detail is not None else {}
        table_id = delta_table_id([(name,) for name in metadata], list(metadata.values()))
        history = (
            session.sql("DESCRIBE HISTORY " + table)
            .where(f"userMetadata = '{marker}'")
            .select("version", "operationMetrics")
            .limit(2)
            .collect()
        )
        if len(history) != 1:
            raise FrameworkError("DATA_INVALID", path="databricks.commit_metadata")
        commit = history[0].asDict()
        version = commit.get("version")
        if type(version) is not int or not 0 <= version <= 2**63 - 1:
            raise FrameworkError("DATA_INVALID", path="databricks.commit_metadata")
        count = (commit.get("operationMetrics") or {}).get("numOutputRows")
        if count is not None and (
            not isinstance(count, str)
            or re.fullmatch(r"[0-9]{1,19}", count) is None
            or int(count) > 2**63 - 1
        ):
            raise FrameworkError("DATA_INVALID", path="databricks.commit_metadata")
        return receipt.model_copy(
            update={
                "row_count": int(count) if count is not None else None,
                "commit_id": json.dumps(
                    {"table_id": table_id, "version": version},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
    except Exception as cause:
        failure = WriteFailure(receipt)
        FrameworkError.__init__(
            failure,
            public_error(cause).code,
            path=f"outputs.{sink.id}",
            retry_safety=receipt.retry_safety,
        )
        raise failure from cause


class DatabricksSparkWriter:
    from gmldf.core.capabilities import Capability
    from gmldf.data_io.databricks import DatabricksSparkReader

    capabilities = (
        Capability(
            id="spark_databricks_delta_create_native",
            operation="write",
            engine="spark",
            profile="local",
            connector="databricks",
            format="delta",
            mode="error_if_exists",
            status="planned",
            install_extra="spark",
            dependencies=DatabricksSparkReader.capabilities[0].dependencies,
        ),
    )

    def __init__(self, connections):
        self._connections = connections

    def validate(self, sink, context):
        from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest

        CapabilityRegistry(self.capabilities).require(
            CapabilityRequest(
                operation="write",
                engine="spark",
                profile="local",
                connector=sink.connector,
                format=sink.format,
                mode=sink.mode,
            ),
            allowed=context.allowed_capabilities,
            path=f"outputs.{sink.id}.connector",
        )
        if sink.connection not in self._connections:
            raise ConfigError(f"outputs.{sink.id}.connection", "named_connection_required")
        validate_sink(sink)
        validate_connection(self._connections[sink.connection], mode="native")
        native_session(self._connections[sink.connection], context)

    def write(self, dataset, sink, context):
        self.validate(sink, context)
        return write_native(self._connections[sink.connection], dataset, sink, context)
