import json
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from gmldf.core.config import StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.polars import PolarsEngine

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "relational"
]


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
        allowed_capabilities=[c.id for c in PolarsEngine.capabilities],
    )


def dataset(name, columns, rows):
    schema = {
        name: {"string": pl.String, "int64": pl.Int64, "float64": pl.Float64}.get(
            dtype, pl.Decimal(10, 2)
        )
        for name, dtype in columns.items()
    }
    return DatasetRef(
        id=name,
        engine="polars",
        materialization="memory",
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in columns.items()],
        row_count=len(rows),
    ).with_handle(pl.DataFrame(rows, schema=schema, orient="row"))


def rows(result):
    return sorted(json.dumps(list(row)) for row in result.handle.rows())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_polars_matches_shared_relational_semantics(case, context):
    if case["operation"] == "join":
        source = {
            side: dataset(side, case[f"{side}_columns"], case[f"{side}_rows"])
            for side in ("left", "right")
        }
        step = StepSpec(
            id="out",
            operation="join",
            inputs=["left", "right"],
            params={"keys": case["keys"], "how": case["how"]},
        )
    else:
        source = dataset("raw", case["columns"], case["rows"])
        step = StepSpec(id="out", operation="aggregate", inputs=["raw"], params=case["params"])
    result = PolarsEngine().transform(source, [step], context)
    assert rows(result) == sorted(json.dumps(row) for row in case["expected_rows"])
    assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]


@pytest.mark.parametrize("how,count", [("inner", 2), ("left", 4), ("right", 4), ("full", 6)])
def test_polars_join_null_and_duplicate_keys_without_rounding_or_mutation(context, how, count):
    left = dataset(
        "left", {"key": "int64", "large": "int64"}, [[1, 2**60 + 1], [1, 2], [None, 3], [2, 4]]
    )
    right = dataset("right", {"key": "int64", "text": "string"}, [[1, "a"], [None, "b"], [3, "c"]])
    before = left.handle.rows()
    step = StepSpec(
        id="joined",
        operation="join",
        inputs=["left", "right"],
        params={"keys": ["key"], "how": how},
    )
    result = PolarsEngine().transform({"left": left, "right": right}, [step], context)
    assert result.row_count == count
    assert 2**60 + 1 in result.handle["large"].to_list()
    assert not result.handle.filter((pl.col("large") == 3) & (pl.col("text") == "b")).height
    assert left.handle.rows() == before


@pytest.mark.parametrize("rows_input", [[], [["a", None], [None, None]]])
def test_polars_empty_and_all_null_groups_preserve_count_sum_and_schema(context, rows_input):
    source = dataset("raw", {"group": "string", "value": "int64"}, rows_input)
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
    result = PolarsEngine().transform(source, [step], context)
    assert result.row_count == len(rows_input)
    assert result.handle["total"].null_count() == len(rows_input)
    assert result.handle["count"].to_list() == [0] * len(rows_input)
    assert result.handle.schema == {"group": pl.String, "total": pl.Int64, "count": pl.Int64}


@pytest.mark.parametrize(
    "dtype,values",
    [("int64", [2**63 - 1, 1]), ("decimal(10,2)", [Decimal("1.23"), Decimal("4.56")])],
)
def test_polars_aggregate_rejects_overflow_and_unverified_decimal_pairs(context, dtype, values):
    source = dataset("raw", {"group": "string", "value": dtype}, [["a", value] for value in values])
    step = StepSpec(
        id="out",
        operation="aggregate",
        inputs=["raw"],
        params={"by": ["group"], "aggregations": {"total": {"column": "value", "function": "sum"}}},
    )
    with pytest.raises(FrameworkError) as caught:
        PolarsEngine().transform(source, [step], context)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize("suffixes", [None, ["_same", "_same"], ["_left", "_right"]])
def test_polars_overlaps_require_explicit_unique_output_suffixes(context, suffixes):
    source = {
        side: dataset(side, {"key": "int64", "value": "string"}, [[1, side]])
        for side in ("left", "right")
    }
    params = {"keys": ["key"], "how": "inner"}
    if suffixes is not None:
        params["suffixes"] = suffixes
    step = StepSpec(id="out", operation="join", inputs=["left", "right"], params=params)
    if suffixes != ["_left", "_right"]:
        with pytest.raises(FrameworkError):
            PolarsEngine().transform(source, [step], context)
    else:
        result = PolarsEngine().transform(source, [step], context)
        assert result.handle.columns == ["key", "value_left", "value_right"]
        assert rows(result) == ['[1, "left", "right"]']


def test_polars_grouped_mean_min_max_match_declared_types_and_preserve_source(context):
    source = dataset(
        "raw", {"group": "string", "value": "int64"}, [["a", 1], ["a", 3], ["b", None]]
    )
    before = source.handle.rows()
    params = {
        "by": ["group"],
        "aggregations": {
            function: {"column": "value", "function": function}
            for function in ("mean", "min", "max")
        },
    }
    result = PolarsEngine().transform(
        source, [StepSpec(id="out", operation="aggregate", inputs=["raw"], params=params)], context
    )
    assert rows(result) == ['["a", 2.0, 1, 3]', '["b", null, null, null]']
    assert result.handle.schema == {
        "group": pl.String,
        "mean": pl.Float64,
        "min": pl.Int64,
        "max": pl.Int64,
    }
    assert source.handle.rows() == before
