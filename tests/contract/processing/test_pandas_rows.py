import json
from pathlib import Path

import pandas as pd
import pytest

from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.processing.pandas import PandasEngine

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "rows"
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_pandas_shared_row_semantics(case):
    engine = PandasEngine()
    context = RunContext(
        identity=RunIdentity(
            run_id="semantics",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/semantics",
        allowed_capabilities=[cap.id for cap in engine.capabilities],
    )
    names = list(case["columns"])
    frame = pd.DataFrame(
        {
            name: pd.array(
                [row[index] for row in case["rows"]],
                dtype={
                    "int64": "Int64",
                    "float64": "Float64",
                    "string": "string",
                    "boolean": "boolean",
                }[dtype],
            )
            for index, (name, dtype) in enumerate(case["columns"].items())
        }
    )
    original = frame.copy(deep=True)
    dataset = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=len(frame),
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in case["columns"].items()],
    ).with_handle(frame)
    step = StepSpec(id="result", operation=case["operation"], inputs=["raw"], params=case["params"])
    if "error" in case:
        with pytest.raises((FrameworkError, ConfigError)) as caught:
            engine.transform(dataset, [step], context)
        code = (
            caught.value.error.code
            if isinstance(caught.value, FrameworkError)
            else caught.value.code
        )
        assert code == case["error"]
    else:
        result = engine.transform(dataset, [step], context)
        assert {column.name: column.dtype for column in result.columns} == case["expected_columns"]

        def value(item):
            if pd.isna(item):
                return None
            return item.isoformat() if isinstance(item, pd.Timestamp) else item

        assert [
            [value(v) for v in row] for row in result.handle.itertuples(index=False, name=None)
        ] == case["expected_rows"]
        assert result.row_count == len(case["expected_rows"])
    pd.testing.assert_frame_equal(frame, original)
    assert names == list(frame.columns)


@pytest.mark.parametrize(
    "operation,params",
    [
        ("filter", {"column": "x", "operator": "is_null", "value": None}),
        ("filter", {"column": "x", "operator": "eq"}),
        ("filter", {"column": "x", "operator": "in", "value": []}),
        ("filter", {"column": "x", "operator": "in", "value": [None]}),
        ("filter", {"column": "x", "operator": "eval", "value": "__import__('os')"}),
        ("fill", {"values": {"x": None}}),
    ],
)
def test_row_parameters_reject_before_accessing_a_handle(operation, params):
    engine = PandasEngine()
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
    with pytest.raises(ConfigError):
        engine.validate_step(
            StepSpec(id="result", inputs=["raw"], operation=operation, params=params), context
        )
