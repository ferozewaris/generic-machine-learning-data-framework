import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pytest

from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "rows"
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_duckdb_matches_portable_row_cases_with_native_relations(case):
    from gmldf.processing.duckdb import DuckDBEngine

    engine = DuckDBEngine()
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in engine.capabilities],
    )
    with duckdb.connect() as connection:
        session_timezone = connection.sql("SELECT current_setting('TimeZone')").fetchall()
        expressions = []
        parameters = []
        for index, (name, dtype) in enumerate(case["columns"].items()):
            native = {
                "string": "VARCHAR",
                "int64": "BIGINT",
                "float64": "DOUBLE",
                "boolean": "BOOLEAN",
            }[dtype]
            expressions.append(f'unnest(?::{native}[]) AS "{name}"')
            parameters.append([row[index] for row in case["rows"]])
        relation = connection.sql("SELECT " + ",".join(expressions), params=parameters)
        source = DatasetRef(
            id="raw",
            engine="duckdb",
            materialization="memory",
            columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in case["columns"].items()],
            row_count=len(case["rows"]),
        ).with_handle(relation)
        step = StepSpec(
            id="out", operation=case["operation"], inputs=["raw"], params=case["params"]
        )
        if "error" in case:
            with pytest.raises((FrameworkError, ConfigError)) as caught:
                engine.transform(source, [step], context)
            code = (
                caught.value.error.code
                if isinstance(caught.value, FrameworkError)
                else caught.value.code
            )
            assert code == case["error"]
        else:
            result = engine.transform(source, [step], context)
            assert isinstance(result.handle, duckdb.DuckDBPyRelation)
            assert {column.name: column.dtype for column in result.columns} == case[
                "expected_columns"
            ]

            def normalized_value(value):
                if isinstance(value, datetime) and value.tzinfo is not None:
                    return value.astimezone(timezone.utc).isoformat()
                return value.isoformat() if hasattr(value, "isoformat") else value

            normalized = [
                [normalized_value(value) for value in row] for row in result.handle.fetchall()
            ]
            assert normalized == case["expected_rows"]
            assert result.row_count == len(case["expected_rows"])
        assert relation.fetchall() == [tuple(row) for row in case["rows"]]
        assert connection.sql("SELECT 7").fetchall() == [(7,)]
        assert connection.sql("SELECT current_setting('TimeZone')").fetchall() == session_timezone


def test_duckdb_provider_import_is_lazy_and_native_runtime_needs_no_dataframe_backend():
    script = """
import importlib.abc, sys
class NativeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pandas','numpy','pyarrow','polars'}: raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,NativeOnly())
from gmldf.processing.duckdb import DuckDBEngine
assert 'duckdb' not in sys.modules
import duckdb
with duckdb.connect() as connection:
    assert connection.sql('SELECT 1').fetchall()==[(1,)]
    from gmldf.core.types import RunContext, RunIdentity, DatasetRef, ColumnSpec
    from gmldf.core.config import StepSpec
    engine=DuckDBEngine()
    context=RunContext(identity=RunIdentity(run_id='run',attempt_id='attempt',config_digest='sha256:'+'a'*64,code_version='test',environment={'python':'3.11'}),artifact_root='file:///tmp/run',allowed_capabilities=[c.id for c in engine.capabilities])
    source=DatasetRef(id='raw',engine='duckdb',materialization='memory',columns=[ColumnSpec(name='x',dtype='int64')]).with_handle(connection.sql('SELECT 2::BIGINT AS x UNION ALL SELECT 1::BIGINT'))
    result=engine.transform(source,[StepSpec(id='out',operation='sort',inputs=['raw'],params={'by':['x']})],context)
    assert result.handle.fetchall()==[(1,),(2,)]
assert not any(n.split('.')[0] in {'pandas','numpy','pyarrow','polars'} for n in sys.modules)
"""
    response = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr


def test_duckdb_escapes_untrusted_identifiers_and_values_without_running_sql():
    from gmldf.processing.duckdb import DuckDBEngine

    name = 'x"; DROP TABLE sentinel;--'
    renamed = 'renamed"; DELETE FROM sentinel;--'
    value = "a'); DROP TABLE sentinel;--"
    engine = DuckDBEngine()
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in engine.capabilities],
    )
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE sentinel AS SELECT 1 AS id")
        relation = connection.sql(
            'SELECT ?::VARCHAR AS "' + name.replace('"', '""') + '"', params=[value]
        )
        source = DatasetRef(
            id="raw",
            engine="duckdb",
            materialization="memory",
            columns=[ColumnSpec(name=name, dtype="string")],
        ).with_handle(relation)
        steps = [
            StepSpec(
                id="filtered",
                operation="filter",
                inputs=["raw"],
                params={"column": name, "operator": "eq", "value": value},
            ),
            StepSpec(
                id="renamed",
                operation="rename",
                inputs=["filtered"],
                params={"columns": {name: renamed}},
            ),
        ]
        result = engine.transform(source, steps, context)
        assert result.handle.columns == [renamed]
        assert result.handle.fetchall() == [(value,)]
        assert connection.sql("SELECT * FROM sentinel").fetchall() == [(1,)]


def test_duckdb_rejects_a_declared_integer_over_native_boolean_values():
    from gmldf.processing.duckdb import DuckDBEngine

    engine = DuckDBEngine()
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in engine.capabilities],
    )
    with duckdb.connect() as connection:
        source = DatasetRef(
            id="raw",
            engine="duckdb",
            materialization="memory",
            columns=[ColumnSpec(name="x", dtype="int64")],
        ).with_handle(connection.sql("SELECT TRUE AS x"))
        with pytest.raises(FrameworkError) as caught:
            engine.transform(
                source,
                [StepSpec(id="out", operation="select", inputs=["raw"], params={"columns": ["x"]})],
                context,
            )
        assert caught.value.error.code == "DATA_INVALID"


def test_duckdb_materialized_result_is_not_reexecuted_against_changed_input():
    from gmldf.processing.duckdb import DuckDBEngine

    engine = DuckDBEngine()
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in engine.capabilities],
    )
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE source AS SELECT 1::BIGINT AS x")
        source = DatasetRef(
            id="raw",
            engine="duckdb",
            materialization="table",
            columns=[ColumnSpec(name="x", dtype="int64")],
        ).with_handle(connection.sql("SELECT * FROM source"))
        result = engine.transform(
            source,
            [StepSpec(id="out", operation="select", inputs=["raw"], params={"columns": ["x"]})],
            context,
        )
        connection.execute("INSERT INTO source VALUES (2)")
        assert source.handle.fetchall() == [(1,), (2,)]
        assert result.handle.fetchall() == [(1,)]
