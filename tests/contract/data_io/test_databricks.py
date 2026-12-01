"""Explicit Databricks mode and local SQL contracts; no workspace certification."""

from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID

import pytest
from test_object_store import context

from gmldf.core.config import ConfigError, ConnectionSpec, SourceSpec
from gmldf.core.secrets import Secret
from gmldf.data_io.databricks import connect_external, validate_connection

TABLE_ID = "12345678-1234-5678-1234-567812345678"


def connection():
    return ConnectionSpec(
        options={
            "mode": "external",
            "server_hostname": "dbc-test.cloud.databricks.com",
            "http_path": "/sql/1.0/warehouses/1234567890abcdef",
        },
        credential_refs={"access_token": "workspace_token"},
    )


def source(**changes):
    return SourceSpec.model_validate(
        {
            "id": "raw",
            "connector": "databricks",
            "format": "delta",
            "connection": "db",
            "table": "catalog.schema.items",
            "columns": {"ID": "int64", "AMOUNT": "decimal", "LABEL": "string"},
            "options": {
                "version": 3,
                "max_rows": 10,
                "max_bytes": 10000,
                "filters": {"LABEL": "λ';DROP TABLE x;--"},
            },
            **changes,
        }
    )


@pytest.mark.parametrize(
    "values",
    [
        {"options": {}},
        {
            "options": {
                "mode": "external",
                "server_hostname": "untrusted.example",
                "http_path": "/sql/1.0/warehouses/test",
            }
        },
        {
            "options": {
                "mode": "external",
                "server_hostname": "dbc-test.cloud.databricks.com",
                "http_path": "/sql/1.0/warehouses/test?token=secret",
            }
        },
        {
            "options": {"mode": "native", "server_hostname": "dbc-test.cloud.databricks.com"},
            "credential_refs": {"access_token": "secret"},
        },
    ],
)
def test_connection_requires_explicit_mode_and_supported_identity_without_access(values):
    with pytest.raises(ConfigError):
        validate_connection(ConnectionSpec.model_validate(values), mode="external")


def test_sql_factory_uses_explicit_rest_native_params_and_owned_timeouts(monkeypatch):
    from databricks import sql

    calls = []
    native = SimpleNamespace()

    def connect(**kwargs):
        calls.append(kwargs)
        return native

    monkeypatch.setattr(sql, "connect", connect)
    assert (
        connect_external(
            connection().options, {"access_token": Secret("testing")}, timeout_seconds=2.5
        )
        is native
    )
    options = calls[0]
    assert options["use_sea"] is True and options["use_kernel"] is False
    assert options["use_inline_params"] is False and options["use_cloud_fetch"] is False
    assert options["enable_telemetry"] is False
    assert options["_socket_timeout"] == 2.5 and options["_retry_stop_after_attempts_count"] == 1
    assert options["_tls_no_verify"] is False and options["_tls_verify_hostname"] is True
    assert options["session_configuration"] == {
        "TIMEZONE": "UTC",
        "ANSI_MODE": "TRUE",
        "STATEMENT_TIMEOUT": "3",
    }


class Cursor:
    def __init__(self, rows):
        self.rows, self.calls, self.closed = list(rows), [], False
        self.description = None

    def execute(self, sql, parameters=()):
        self.calls.append((sql, parameters))
        self.description = (
            [("format",), ("id",)]
            if sql.startswith("DESCRIBE DETAIL")
            else [("ID",), ("AMOUNT",), ("LABEL",)]
        )

    def fetchone(self):
        return ("delta", TABLE_ID)

    def fetchmany(self, count):
        rows, self.rows = self.rows[:count], self.rows[count:]
        return rows

    def close(self):
        self.closed = True


class Client:
    def __init__(self, rows):
        self.selected = Cursor(rows)
        self.closed, self.settings = False, None

    def cursor(self, **kwargs):
        self.settings = kwargs
        return self.selected

    def close(self):
        self.closed = True


def test_external_query_pins_delta_version_without_interpolating_values(tmp_path):
    from gmldf.data_io.databricks import read_external

    client = Client([(1, Decimal("123.450"), "λ"), (2, None, None)])
    result = read_external(
        lambda *args, **kwargs: client,
        connection(),
        source(),
        context(tmp_path, credential_resolver=lambda ref: "secret"),
    )
    assert result.handle["AMOUNT"].tolist() == [Decimal("123.450"), None]
    assert '"version":3' in result.source_version and str(UUID(TABLE_ID)) in result.source_version
    sql, parameters = client.selected.calls[-1]
    assert "VERSION AS OF 3" in sql and "DROP" not in sql and parameters == ("λ';DROP TABLE x;--",)
    assert client.settings["row_limit"] == 11 and client.settings["buffer_size_bytes"] <= 10000
    assert client.closed and client.selected.closed


def test_external_materialization_limits_close_all_owned_resources(tmp_path):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks import read_external

    client = Client([(1, Decimal("123.450"), "λ")])
    selected = source(options={"version": 3, "max_rows": 10, "max_bytes": 1})
    with pytest.raises(FrameworkError) as error:
        read_external(
            lambda *args, **kwargs: client,
            connection(),
            selected,
            context(tmp_path, credential_resolver=lambda ref: "secret"),
        )
    assert error.value.error.code == "RESOURCE_LIMIT" and client.closed and client.selected.closed


class NativeFrame:
    isStreaming = False

    def __init__(self):
        self.schema = SimpleNamespace(
            fields=[
                SimpleNamespace(
                    name="ID",
                    nullable=False,
                    dataType=SimpleNamespace(simpleString=lambda: "bigint"),
                )
            ]
        )

    def select(self, *names):
        assert names == ("`ID`",)
        return self

    def collect(self):
        pytest.fail("native business rows were collected on the driver")

    def toPandas(self):
        pytest.fail("native business rows were converted to pandas")


class NativeSession:
    def __init__(self):
        self.frame = NativeFrame()
        self.calls = []
        self.conf = SimpleNamespace(get=lambda key: "dbc-test.cloud.databricks.com")
        self.read = self

    def sql(self, statement):
        self.calls.append(statement)
        assert statement.startswith("DESCRIBE DETAIL ")
        return SimpleNamespace(
            first=lambda: SimpleNamespace(asDict=lambda: {"format": "delta", "id": TABLE_ID})
        )

    def option(self, key, value):
        self.calls.append((key, value))
        return self

    def table(self, table):
        self.calls.append(table)
        return self.frame

    def stop(self):
        pytest.fail("library stopped caller-owned Spark session")


def test_native_mode_uses_supplied_session_and_version_without_driver_extraction(
    tmp_path, monkeypatch
):
    import pyspark.sql

    from gmldf.data_io.databricks import read_native

    monkeypatch.setattr(pyspark.sql, "SparkSession", NativeSession)
    monkeypatch.setattr(pyspark.sql, "DataFrame", NativeFrame)
    session = NativeSession()
    selected = source(columns={"ID": "int64"}, options={"version": 3})
    native_connection = ConnectionSpec(
        options={"mode": "native", "server_hostname": "dbc-test.cloud.databricks.com"}
    )
    result = read_native(native_connection, selected, context(tmp_path, engine_session=session))
    assert (
        result.engine == "spark" and result.materialization == "table" and result.row_count is None
    )
    assert result.handle is session.frame and ("versionAsOf", 3) in session.calls
    assert '"mode":"native"' in result.source_version
    assert result.columns[0].dtype == "int64"


def test_native_mode_rejects_wrong_workspace_before_table_access(tmp_path, monkeypatch):
    import pyspark.sql

    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks import read_native

    monkeypatch.setattr(pyspark.sql, "SparkSession", NativeSession)
    session = NativeSession()
    session.conf = SimpleNamespace(get=lambda key: "different.cloud.databricks.com")
    native_connection = ConnectionSpec(
        options={"mode": "native", "server_hostname": "dbc-test.cloud.databricks.com"}
    )
    with pytest.raises(FrameworkError):
        read_native(
            native_connection,
            source(columns={"ID": "int64"}, options={"version": 3}),
            context(tmp_path, engine_session=session),
        )
    assert not session.calls


def test_external_provider_is_selected_but_unverified_before_identity(tmp_path):
    from gmldf.core.config import validate_config
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks import DatabricksSparkReader, DatabricksSQLReader
    from gmldf.execution.local import _providers

    config = validate_config(
        {
            "schema_version": 1,
            "name": "db_read",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "steps": [],
            "connections": {"db": connection().model_dump()},
            "sources": [source().model_dump()],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "raw",
                    "connector": "csv",
                    "location": "result.csv",
                    "options": {"encoding": "utf-8", "delimiter": ",", "null_value": "NULL"},
                }
            ],
        }
    )
    reader = _providers(config).readers["databricks"]
    assert isinstance(reader, DatabricksSQLReader)
    assert all(
        cap.status == "planned"
        for cap in (*reader.capabilities, *DatabricksSparkReader(config.connections).capabilities)
    )
    with pytest.raises(FrameworkError) as error:
        reader.read(config.sources[0], context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


def native_write_example(tmp_path, monkeypatch, *, write_error=None, metadata_error=False):
    import pyspark.sql

    from gmldf.core.config import OutputSpec
    from gmldf.core.types import ColumnSpec, DatasetRef

    class Writer:
        def __init__(self):
            self.options = {}
            self.target = None

        def format(self, value):
            assert value == "delta"
            return self

        def mode(self, value):
            assert value == "errorifexists"
            return self

        def option(self, key, value):
            self.options[key] = value
            return self

        def saveAsTable(self, table):
            self.target = table
            if write_error:
                raise write_error

    class History:
        def where(self, expression):
            assert session.frame.write.options["userMetadata"] in expression
            return self

        def select(self, *names):
            assert names == ("version", "operationMetrics")
            return self

        def limit(self, count):
            assert count == 2
            return self

        def collect(self):
            return [
                SimpleNamespace(
                    asDict=lambda: {"version": 7, "operationMetrics": {"numOutputRows": "2"}}
                )
            ]

    class Session(NativeSession):
        def sql(self, statement):
            if metadata_error:
                raise RuntimeError("metadata unavailable")
            if statement.startswith("DESCRIBE HISTORY"):
                return History()
            return super().sql(statement)

    monkeypatch.setattr(pyspark.sql, "SparkSession", Session)
    monkeypatch.setattr(pyspark.sql, "DataFrame", NativeFrame)
    session = Session()
    session.frame.write = Writer()
    session.frame.sparkSession = session
    dataset = DatasetRef(
        id="raw",
        engine="spark",
        materialization="table",
        columns=[ColumnSpec(name="ID", dtype="int64", nullable=False)],
        source_version="input:3",
    ).with_handle(session.frame)
    sink = OutputSpec(
        id="out",
        dataset="raw",
        connector="databricks",
        format="delta",
        connection="db",
        table="catalog.schema.results",
    )
    selected = ConnectionSpec(
        options={"mode": "native", "server_hostname": "dbc-test.cloud.databricks.com"}
    )
    return selected, dataset, sink, context(tmp_path, engine_session=session), session


def test_native_write_records_actual_commit_without_collecting_business_rows(tmp_path, monkeypatch):
    import json

    from gmldf.core.types import WriteReceipt
    from gmldf.data_io.databricks_write import write_native

    connection, dataset, sink, ctx, session = native_write_example(tmp_path, monkeypatch)
    result = write_native(connection, dataset, sink, ctx)
    assert result.commit_status == "committed" and result.row_count == 2
    persisted = WriteReceipt.model_validate_json(result.model_dump_json())
    assert json.loads(persisted.commit_id) == {"table_id": TABLE_ID, "version": 7}
    assert persisted.source_version == "input:3"
    assert session.frame.write.target == "`catalog`.`schema`.`results`"


@pytest.mark.parametrize("metadata_error,expected", [(False, "unknown"), (True, "committed")])
def test_native_write_keeps_acknowledged_commit_on_metadata_failure(
    tmp_path, monkeypatch, metadata_error, expected
):
    from gmldf.core.local_files import WriteFailure
    from gmldf.data_io.databricks_write import write_native

    args = native_write_example(
        tmp_path,
        monkeypatch,
        write_error=None if metadata_error else RuntimeError("lost ack"),
        metadata_error=metadata_error,
    )
    with pytest.raises(WriteFailure) as error:
        write_native(*args[:4])
    assert error.value.receipt.commit_status == expected
    assert error.value.receipt.commit_id is None


def test_native_write_rejects_frame_from_another_session_before_write(tmp_path, monkeypatch):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks_write import write_native

    connection, dataset, sink, ctx, session = native_write_example(tmp_path, monkeypatch)
    session.frame.sparkSession = object()
    with pytest.raises(FrameworkError):
        write_native(connection, dataset, sink, ctx)
    assert session.frame.write.target is None


def test_native_public_provider_selection_keeps_unverified_capabilities_guarded(tmp_path):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks import DatabricksSparkReader
    from gmldf.data_io.databricks_write import DatabricksSparkWriter
    from gmldf.execution.local import _data_providers

    config = SimpleNamespace(engine="spark", kind="data", connections={}, sources=[], outputs=[])
    providers = _data_providers(config, session=object())
    assert isinstance(providers.readers["databricks"], DatabricksSparkReader)
    assert isinstance(providers.writers["databricks"], DatabricksSparkWriter)
    sink = __import__("gmldf.core.config", fromlist=["OutputSpec"]).OutputSpec(
        id="out", dataset="raw", connector="databricks", format="delta", table="c.s.t"
    )
    with pytest.raises(FrameworkError) as error:
        providers.writers["databricks"].validate(sink, context(tmp_path))
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


@pytest.mark.parametrize(
    "declared_nullable,native_nullable,allowed", [(True, False, True), (False, True, False)]
)
def test_native_write_accepts_stronger_physical_nullability_without_weakening_contract(
    tmp_path, monkeypatch, declared_nullable, native_nullable, allowed
):
    from gmldf.core.errors import FrameworkError
    from gmldf.data_io.databricks_write import write_native

    connection, dataset, sink, ctx, session = native_write_example(tmp_path, monkeypatch)
    dataset = dataset.model_copy(
        update={"columns": [dataset.columns[0].model_copy(update={"nullable": declared_nullable})]}
    )
    session.frame.schema.fields[0].nullable = native_nullable
    if allowed:
        assert write_native(connection, dataset, sink, ctx).commit_status == "committed"
    else:
        with pytest.raises(FrameworkError):
            write_native(connection, dataset, sink, ctx)
        assert session.frame.write.target is None
