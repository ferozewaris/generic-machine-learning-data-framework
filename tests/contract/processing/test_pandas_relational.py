import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from gmldf.core.config import StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.pandas import PandasEngine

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
        allowed_capabilities=[c.id for c in PandasEngine.capabilities],
    )


def dataset(name, columns, rows):
    frame = pd.DataFrame(
        {
            column: pd.array(
                [row[index] for row in rows],
                dtype={"string": "string", "int64": "Int64", "float64": "Float64"}.get(
                    dtype, "object"
                ),
            )
            for index, (column, dtype) in enumerate(columns.items())
        }
    )
    return DatasetRef(
        id=name,
        engine="pandas",
        materialization="memory",
        columns=[ColumnSpec(name=column, dtype=dtype) for column, dtype in columns.items()],
        row_count=len(frame),
    ).with_handle(frame)


def rows(result):
    return sorted(
        json.dumps([None if pd.isna(v) else v for v in row], default=lambda value: value.item())
        for row in result.handle.itertuples(index=False, name=None)
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_relational_shared_contract(case, context):
    if case["operation"] == "join":
        source = {
            side: dataset(side, case[f"{side}_columns"], case[f"{side}_rows"])
            for side in ("left", "right")
        }
        step = StepSpec(
            id="result",
            operation="join",
            inputs=["left", "right"],
            params={"keys": case["keys"], "how": case["how"]},
        )
    else:
        source = dataset("raw", case["columns"], case["rows"])
        step = StepSpec(id="result", operation="aggregate", inputs=["raw"], params=case["params"])
    result = PandasEngine().transform(source, [step], context)
    assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]
    assert rows(result) == sorted(json.dumps(row) for row in case["expected_rows"])


@pytest.mark.parametrize("how,count", [("inner", 2), ("left", 4), ("right", 4), ("full", 6)])
def test_join_nulls_never_match_for_any_join_type_and_inputs_are_unchanged(context, how, count):
    left = dataset(
        "left", {"key": "int64", "left": "string"}, [[1, "a"], [1, "b"], [None, "c"], [2, "d"]]
    )
    right = dataset("right", {"key": "int64", "right": "string"}, [[1, "x"], [None, "y"], [3, "z"]])
    originals = [d.handle.copy(deep=True) for d in (left, right)]
    step = StepSpec(
        id="joined",
        operation="join",
        inputs=["left", "right"],
        params={"keys": ["key"], "how": how},
    )
    result = PandasEngine().transform({"left": left, "right": right}, [step], context)
    assert result.row_count == count
    assert all(
        not (row[1] == "c" and row[2] == "y")
        for row in (json.loads(value) for value in rows(result))
    )
    for source, original in zip((left, right), originals, strict=True):
        pd.testing.assert_frame_equal(source.handle, original)


@pytest.mark.parametrize("rows_input", [[], [["a", None], [None, None]]])
def test_group_empty_and_all_null_values_preserve_schema_and_explicit_count(context, rows_input):
    source = dataset("raw", {"group": "string", "value": "int64"}, rows_input)
    params = {
        "by": ["group"],
        "aggregations": {
            "total": {"column": "value", "function": "sum"},
            "count": {"column": "value", "function": "count"},
        },
    }
    result = PandasEngine().transform(
        source,
        [StepSpec(id="grouped", operation="aggregate", inputs=["raw"], params=params)],
        context,
    )
    assert result.row_count == len(rows_input)
    assert {c.name: c.dtype for c in result.columns} == {
        "group": "string",
        "total": "int64",
        "count": "int64",
    }
    assert result.handle["total"].isna().all()
    assert result.handle["count"].tolist() == [0] * len(rows_input)


@pytest.mark.parametrize(
    "dtype,values",
    [("int64", [2**63 - 1, 1]), ("decimal(10,2)", [Decimal("1.23"), Decimal("4.56")])],
)
def test_aggregate_rejects_overflow_and_unverified_decimal_precision(context, dtype, values):
    source = dataset("raw", {"group": "string", "value": dtype}, [["a", v] for v in values])
    step = StepSpec(
        id="grouped",
        operation="aggregate",
        inputs=["raw"],
        params={"by": ["group"], "aggregations": {"total": {"column": "value", "function": "sum"}}},
    )
    with pytest.raises(FrameworkError) as caught:
        PandasEngine().transform(source, [step], context)
    assert caught.value.error.code == "DATA_INVALID"


def test_outer_join_does_not_round_native_integer_values_when_nulls_are_introduced(context):
    left = dataset("left", {"key": "int64", "large": "int64"}, [[1, 2**60 + 1]])
    left = left.with_handle(pd.DataFrame({"key": [1], "large": [2**60 + 1]}))
    right = dataset("right", {"key": "int64", "value": "string"}, [[1, "a"], [2, "b"]])
    step = StepSpec(
        id="joined",
        operation="join",
        inputs=["left", "right"],
        params={"keys": ["key"], "how": "full"},
    )
    result = PandasEngine().transform({"left": left, "right": right}, [step], context)
    assert int(result.handle.loc[result.handle["key"] == 1, "large"].iloc[0]) == 2**60 + 1
    assert str(result.handle["large"].dtype) == "Int64"


@pytest.mark.parametrize(
    "params",
    [
        {"by": ["group"], "aggregations": {"": {"column": "value", "function": "count"}}},
        {
            "by": ["group", "group"],
            "aggregations": {"total": {"column": "value", "function": "sum"}},
        },
        {"by": ["group"], "aggregations": {"group": {"column": "value", "function": "count"}}},
    ],
)
def test_invalid_aggregate_names_reject_in_preflight(context, params):
    from gmldf.core.config import ConfigError

    with pytest.raises(ConfigError):
        PandasEngine().validate_step(
            StepSpec(id="out", operation="aggregate", inputs=["raw"], params=params), context
        )


@pytest.mark.parametrize("suffixes", [None, ["_same", "_same"], ["_left", "_right"]])
def test_overlapping_nonkey_names_need_explicit_collision_free_suffixes(context, suffixes):
    source = {
        side: dataset(side, {"key": "int64", "value": "string"}, [[1, side]])
        for side in ("left", "right")
    }
    params = {"keys": ["key"], "how": "inner"}
    if suffixes is not None:
        params["suffixes"] = suffixes
    step = StepSpec(id="joined", operation="join", inputs=["left", "right"], params=params)
    if suffixes != ["_left", "_right"]:
        with pytest.raises(FrameworkError):
            PandasEngine().transform(source, [step], context)
    else:
        result = PandasEngine().transform(source, [step], context)
        assert list(result.handle.columns) == ["key", "value_left", "value_right"]
        assert rows(result) == ['[1, "left", "right"]']


def test_grouped_mean_min_max_use_declared_output_types_without_mutating_source(context):
    source = dataset(
        "raw", {"group": "string", "value": "int64"}, [["a", 1], ["a", 3], ["b", None]]
    )
    original = source.handle.copy(deep=True)
    params = {
        "by": ["group"],
        "aggregations": {
            function: {"column": "value", "function": function}
            for function in ("mean", "min", "max")
        },
    }
    result = PandasEngine().transform(
        source,
        [StepSpec(id="grouped", operation="aggregate", inputs=["raw"], params=params)],
        context,
    )
    assert rows(result) == ['["a", 2.0, 1, 3]', '["b", null, null, null]']
    assert {c.name: c.dtype for c in result.columns} == {
        "group": "string",
        "mean": "float64",
        "min": "int64",
        "max": "int64",
    }
    pd.testing.assert_frame_equal(source.handle, original)
