import json
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from gmldf.core.config import StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.duckdb import DuckDBEngine

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "relational"
]


@pytest.fixture
def connection():
    with duckdb.connect() as connection:
        yield connection


@pytest.fixture
def context():
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in DuckDBEngine.capabilities],
    )


def dataset(connection, name, columns, rows):
    fields, values = [], []
    for index, (column, dtype) in enumerate(columns.items()):
        sql_type = {"string": "VARCHAR", "int64": "BIGINT", "float64": "DOUBLE"}.get(
            dtype, "DECIMAL(10,2)"
        )
        fields.append(f'unnest(?::{sql_type}[]) AS "{column}"')
        values.append([row[index] for row in rows])
    relation = connection.sql("SELECT " + ",".join(fields), params=values)
    return DatasetRef(
        id=name,
        engine="duckdb",
        materialization="memory",
        columns=[ColumnSpec(name=column, dtype=dtype) for column, dtype in columns.items()],
        row_count=len(rows),
    ).with_handle(relation)


def rows(result):
    return sorted(json.dumps(list(row)) for row in result.handle.fetchall())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_duckdb_matches_shared_relational_values_and_schemas(connection, context, case):
    if case["operation"] == "join":
        source = {
            side: dataset(connection, side, case[f"{side}_columns"], case[f"{side}_rows"])
            for side in ("left", "right")
        }
        step = StepSpec(
            id="out",
            operation="join",
            inputs=["left", "right"],
            params={"keys": case["keys"], "how": case["how"]},
        )
    else:
        source = dataset(connection, "raw", case["columns"], case["rows"])
        step = StepSpec(id="out", operation="aggregate", inputs=["raw"], params=case["params"])
    result = DuckDBEngine().transform(source, [step], context)
    assert rows(result) == sorted(json.dumps(row) for row in case["expected_rows"])
    assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]


@pytest.mark.parametrize("how,count", [("inner", 2), ("left", 4), ("right", 4), ("full", 6)])
def test_duckdb_joins_keep_nulls_unmatched_duplicates_and_exact_large_integers(
    connection, context, how, count
):
    left = dataset(
        connection,
        "left",
        {"key": "int64", "large": "int64"},
        [[1, 2**60 + 1], [1, 2], [None, 3], [2, 4]],
    )
    right = dataset(
        connection, "right", {"key": "int64", "text": "string"}, [[1, "a"], [None, "b"], [3, "c"]]
    )
    step = StepSpec(
        id="out", operation="join", inputs=["left", "right"], params={"keys": ["key"], "how": how}
    )
    result = DuckDBEngine().transform({"left": left, "right": right}, [step], context)
    assert result.row_count == count
    normalized = [json.loads(row) for row in rows(result)]
    assert 2**60 + 1 in [row[1] for row in normalized]
    assert not any(row[1] == 3 and row[2] == "b" for row in normalized)
    assert left.handle.fetchall() == [(1, 2**60 + 1), (1, 2), (None, 3), (2, 4)]
    assert connection.sql("SELECT 7").fetchall() == [(7,)]


@pytest.mark.parametrize("rows_input", [[], [["a", None], [None, None]]])
def test_duckdb_empty_and_all_null_groups_keep_schema_and_count_semantics(
    connection, context, rows_input
):
    source = dataset(connection, "raw", {"group": "string", "value": "int64"}, rows_input)
    step = StepSpec(
        id="out",
        operation="aggregate",
        inputs=["raw"],
        params={
            "by": ["group"],
            "aggregations": {
                "total": {"column": "value", "function": "sum"},
                "count": {"column": "value", "function": "count"},
            },
        },
    )
    result = DuckDBEngine().transform(source, [step], context)
    assert result.row_count == len(rows_input)
    assert all(row[1] is None and row[2] == 0 for row in result.handle.fetchall())
    assert [str(t) for t in result.handle.types] == ["VARCHAR", "BIGINT", "BIGINT"]


@pytest.mark.parametrize(
    "dtype,values",
    [("int64", [2**63 - 1, 1]), ("decimal(10,2)", [Decimal("1.23"), Decimal("4.56")])],
)
def test_duckdb_aggregate_rejects_overflow_and_unverified_decimal_precision(
    connection, context, dtype, values
):
    source = dataset(
        connection, "raw", {"group": "string", "value": dtype}, [["a", value] for value in values]
    )
    step = StepSpec(
        id="out",
        operation="aggregate",
        inputs=["raw"],
        params={"by": ["group"], "aggregations": {"total": {"column": "value", "function": "sum"}}},
    )
    with pytest.raises(FrameworkError) as caught:
        DuckDBEngine().transform(source, [step], context)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize("suffixes", [None, ["_same", "_same"], ["_left", "_right"]])
def test_duckdb_explicit_suffixes_cannot_create_colliding_output_names(
    connection, context, suffixes
):
    source = {
        side: dataset(connection, side, {"key": "int64", "value": "string"}, [[1, side]])
        for side in ("left", "right")
    }
    params = {"keys": ["key"], "how": "inner"}
    if suffixes is not None:
        params["suffixes"] = suffixes
    step = StepSpec(id="out", operation="join", inputs=["left", "right"], params=params)
    if suffixes != ["_left", "_right"]:
        with pytest.raises(FrameworkError):
            DuckDBEngine().transform(source, [step], context)
    else:
        result = DuckDBEngine().transform(source, [step], context)
        assert result.handle.columns == ["key", "value_left", "value_right"]
        assert rows(result) == ['[1, "left", "right"]']


def test_duckdb_grouped_mean_min_max_preserve_native_types_and_caller_data(connection, context):
    source = dataset(
        connection, "raw", {"group": "string", "value": "int64"}, [["a", 1], ["a", 3], ["b", None]]
    )
    params = {
        "by": ["group"],
        "aggregations": {
            function: {"column": "value", "function": function}
            for function in ("mean", "min", "max")
        },
    }
    result = DuckDBEngine().transform(
        source, [StepSpec(id="out", operation="aggregate", inputs=["raw"], params=params)], context
    )
    assert rows(result) == ['["a", 2.0, 1, 3]', '["b", null, null, null]']
    assert [str(t) for t in result.handle.types] == ["VARCHAR", "DOUBLE", "BIGINT", "BIGINT"]
    assert source.handle.fetchall() == [("a", 1), ("a", 3), ("b", None)]


def test_duckdb_multiple_join_keys_reject_partial_null_matches(connection, context):
    left = dataset(
        connection,
        "left",
        {"id": "int64", "part": "string", "left": "string"},
        [[1, "a", "L"], [1, None, "N"]],
    )
    right = dataset(
        connection,
        "right",
        {"id": "int64", "part": "string", "right": "string"},
        [[1, "a", "R"], [1, None, "Q"]],
    )
    step = StepSpec(
        id="out",
        operation="join",
        inputs=["left", "right"],
        params={"keys": ["id", "part"], "how": "inner"},
    )
    result = DuckDBEngine().transform({"left": left, "right": right}, [step], context)
    assert rows(result) == ['[1, "a", "L", "R"]']
