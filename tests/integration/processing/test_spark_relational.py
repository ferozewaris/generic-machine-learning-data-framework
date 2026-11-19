import json
from pathlib import Path

import pytest
from test_spark_rows import context as make_context
from test_spark_rows import dataset as make_dataset

from gmldf.core.config import StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.processing.spark import SparkEngine

pytestmark = pytest.mark.integration

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "relational"
]


@pytest.fixture
def connection(spark):
    return spark


@pytest.fixture
def context():
    return make_context(SparkEngine())


def dataset(connection, name, columns, rows):
    return make_dataset(connection, columns, rows, name)


def rows(result):
    return sorted(json.dumps(list(row)) for row in result.handle.collect())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_spark_matches_shared_relational_values_and_schemas(connection, context, case):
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
    result = SparkEngine().transform(source, [step], context)
    assert rows(result) == sorted(json.dumps(row) for row in case["expected_rows"])
    assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]


@pytest.mark.parametrize("how,count", [("inner", 2), ("left", 4), ("right", 4), ("full", 6)])
def test_spark_joins_keep_nulls_unmatched_duplicates_and_exact_large_integers(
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
    result = SparkEngine().transform({"left": left, "right": right}, [step], context)
    assert result.handle.count() == count
    normalized = [json.loads(row) for row in rows(result)]
    assert 2**60 + 1 in [row[1] for row in normalized]
    assert not any(row[1] == 3 and row[2] == "b" for row in normalized)
    assert left.handle.collect() == [(1, 2**60 + 1), (1, 2), (None, 3), (2, 4)]
    assert connection.sql("SELECT 7").collect() == [(7,)]


@pytest.mark.parametrize("rows_input", [[], [["a", None], [None, None]]])
def test_spark_empty_and_all_null_groups_keep_schema_and_count_semantics(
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
    result = SparkEngine().transform(source, [step], context)
    assert result.handle.count() == len(rows_input)
    assert all(row[1] is None and row[2] == 0 for row in result.handle.collect())
    assert [field.dataType.simpleString() for field in result.handle.schema] == [
        "string",
        "bigint",
        "bigint",
    ]


@pytest.mark.parametrize(
    "dtype,values",
    [("int64", [2**63 - 1, 1])],
)
def test_spark_aggregate_rejects_overflow_and_unverified_decimal_precision(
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
        SparkEngine().transform(source, [step], context)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize("suffixes", [None, ["_same", "_same"], ["_left", "_right"]])
def test_spark_explicit_suffixes_cannot_create_colliding_output_names(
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
            SparkEngine().transform(source, [step], context)
    else:
        result = SparkEngine().transform(source, [step], context)
        assert result.handle.columns == ["key", "value_left", "value_right"]
        assert rows(result) == ['[1, "left", "right"]']


def test_spark_grouped_mean_min_max_preserve_native_types_and_caller_data(connection, context):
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
    result = SparkEngine().transform(
        source, [StepSpec(id="out", operation="aggregate", inputs=["raw"], params=params)], context
    )
    assert rows(result) == ['["a", 2.0, 1, 3]', '["b", null, null, null]']
    assert [field.dataType.simpleString() for field in result.handle.schema] == [
        "string",
        "double",
        "bigint",
        "bigint",
    ]
    assert source.handle.collect() == [("a", 1), ("a", 3), ("b", None)]


def test_spark_multiple_join_keys_reject_partial_null_matches(connection, context):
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
    result = SparkEngine().transform({"left": left, "right": right}, [step], context)
    assert rows(result) == ['[1, "a", "L", "R"]']


def test_relational_provider_never_collects_rows_or_uses_pandas(connection, context, monkeypatch):
    from pyspark.sql import DataFrame
    from pyspark.sql.classic.dataframe import DataFrame as ClassicDataFrame

    source = dataset(connection, "raw", {"group": "string", "value": "int64"}, [["a", 1], ["a", 2]])

    def forbidden(*args, **kwargs):
        raise AssertionError("driver_materialization_forbidden")

    with monkeypatch.context() as patch:
        for cls in (DataFrame, ClassicDataFrame):
            patch.setattr(cls, "collect", forbidden)
            patch.setattr(cls, "toPandas", forbidden)
            patch.setattr(cls, "toLocalIterator", forbidden)
        result = SparkEngine().transform(
            source,
            [
                StepSpec(
                    id="out",
                    operation="aggregate",
                    inputs=["raw"],
                    params={
                        "by": ["group"],
                        "aggregations": {"total": {"column": "value", "function": "sum"}},
                    },
                )
            ],
            context,
        )
        joined = SparkEngine().transform(
            {
                "left": source.model_copy(update={"id": "left"}),
                "right": source.model_copy(update={"id": "right"}),
            },
            [
                StepSpec(
                    id="joined",
                    operation="join",
                    inputs=["left", "right"],
                    params={"keys": ["group"], "how": "inner", "suffixes": ["_l", "_r"]},
                )
            ],
            context,
        )
    assert joined.handle.count() == 4
    assert result.handle.collect() == [("a", 3)]


@pytest.mark.parametrize("ansi", ["true", "false"])
def test_group_sum_rejects_overflow_with_either_ansi_mode(connection, context, ansi):
    session = connection.newSession()
    session.conf.set("spark.sql.ansi.enabled", ansi)
    source = dataset(
        session, "raw", {"group": "string", "value": "int64"}, [["a", 2**63 - 1], ["a", 1]]
    )
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        SparkEngine().transform(
            source,
            [
                StepSpec(
                    id="out",
                    operation="aggregate",
                    inputs=["raw"],
                    params={
                        "by": ["group"],
                        "aggregations": {"total": {"column": "value", "function": "sum"}},
                    },
                )
            ],
            context,
        )
    assert session.conf.get("spark.sql.ansi.enabled") == ansi
