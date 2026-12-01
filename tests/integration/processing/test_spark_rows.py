import json
import subprocess
import sys
from datetime import timezone
from pathlib import Path

import pytest
from pyspark.sql import types as T

from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity

pytestmark = pytest.mark.integration
CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "rows"
]


def context(engine):
    return RunContext(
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


def dataset(spark, columns, rows, name="raw"):
    types = {
        "int64": T.LongType(),
        "float64": T.DoubleType(),
        "string": T.StringType(),
        "boolean": T.BooleanType(),
    }
    frame = spark.createDataFrame(
        rows, T.StructType([T.StructField(n, types[d], True) for n, d in columns.items()])
    )
    return DatasetRef(
        id=name,
        engine="spark",
        materialization="table",
        columns=[ColumnSpec(name=n, dtype=d) for n, d in columns.items()],
        row_count=len(rows),
    ).with_handle(frame)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_spark_shared_rows(spark, case):
    from gmldf.processing.spark import SparkEngine

    engine = SparkEngine()
    source = dataset(spark, case["columns"], case["rows"])
    step = StepSpec(id="out", operation=case["operation"], inputs=["raw"], params=case["params"])
    if "error" in case:
        with pytest.raises((FrameworkError, ConfigError)) as caught:
            engine.transform(source, [step], context(engine))
        assert (
            caught.value.error.code
            if isinstance(caught.value, FrameworkError)
            else caught.value.code
        ) == case["error"]
    else:
        result = engine.transform(source, [step], context(engine))
        assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]
        # Compare timestamp instants in SQL; Python's Spark conversion uses the host timezone.
        frame = result.handle
        if any(c.dtype == "timestamp" for c in result.columns):
            from pyspark.sql import functions as F

            frame = frame.select(
                *[
                    F.unix_micros(F.col(c.name)).alias(c.name)
                    if c.dtype == "timestamp"
                    else F.col(c.name)
                    for c in result.columns
                ]
            )
            from datetime import datetime

            expected = [
                [
                    int(datetime.fromisoformat(v).astimezone(timezone.utc).timestamp() * 1_000_000)
                    for v in row
                ]
                for row in case["expected_rows"]
            ]
        else:
            expected = case["expected_rows"]
        actual = [list(row) for row in frame.collect()]
        assert sorted(actual, key=repr) == sorted(expected, key=repr)
        assert result.row_count in {None, len(expected)}
        assert result.handle is not source.handle
    assert [list(row) for row in source.handle.collect()] == case["rows"]


@pytest.mark.parametrize("ansi", ["true", "false"])
def test_invalid_cast_is_rejected_independent_of_caller_ansi(spark, ansi):
    from gmldf.processing.spark import SparkEngine

    session = spark.newSession()
    session.conf.set("spark.sql.ansi.enabled", ansi)
    source = dataset(session, {"value": "string"}, [["oops"]])
    engine = SparkEngine()
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        engine.transform(
            source,
            [
                StepSpec(
                    id="out",
                    operation="cast",
                    inputs=["raw"],
                    params={"columns": {"value": "int64"}},
                )
            ],
            context(engine),
        )
    assert session.conf.get("spark.sql.ansi.enabled") == ansi
    assert session.range(1).count() == 1


def test_spark_import_is_lazy_and_base_still_imports_without_spark():
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'pyspark','pandas','numpy','pyarrow'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,Block())
import gmldf
from gmldf.processing.spark import SparkEngine
assert 'pyspark' not in sys.modules
assert SparkEngine.capabilities
"""
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_explicit_sort_orders_keys_and_nulls_across_partitions(spark):
    from gmldf.processing.spark import SparkEngine

    source = dataset(spark, {"key": "int64", "tie": "int64"}, [[2, 1], [1, 2], [None, 0], [1, 3]])
    source = source.with_handle(source.handle.repartition(2))
    engine = SparkEngine()
    result = engine.transform(
        source,
        [
            StepSpec(
                id="out",
                operation="sort",
                inputs=["raw"],
                params={"by": ["key", "tie"], "ascending": [True, False], "nulls": "last"},
            )
        ],
        context(engine),
    )
    assert [tuple(row) for row in result.handle.collect()] == [(1, 3), (1, 2), (2, 1), (None, 0)]


def test_temporal_conversion_rejects_non_utc_session_without_reconfiguration(spark):
    from gmldf.processing.spark import SparkEngine

    session = spark.newSession()
    session.conf.set("spark.sql.session.timeZone", "Pacific/Auckland")
    source = dataset(session, {"time": "string"}, [["2024-01-01"]])
    engine = SparkEngine()
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        engine.transform(
            source,
            [
                StepSpec(
                    id="out",
                    operation="cast",
                    inputs=["raw"],
                    params={"columns": {"time": "date"}, "date_formats": {"time": "%Y-%m-%d"}},
                )
            ],
            context(engine),
        )
    assert session.conf.get("spark.sql.session.timeZone") == "Pacific/Auckland"
    assert session.range(1).count() == 1
