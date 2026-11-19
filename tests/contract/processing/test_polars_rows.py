import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from gmldf.core.config import ConfigError, StepSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity

CASES = json.loads((Path(__file__).parents[2] / "fixtures/processing/edge_cases.json").read_text())[
    "rows"
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_polars_matches_shared_row_contract_without_pandas(case):
    from gmldf.processing.polars import PolarsEngine

    engine = PolarsEngine()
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
    schema = {
        name: {
            "int64": pl.Int64,
            "float64": pl.Float64,
            "string": pl.String,
            "boolean": pl.Boolean,
        }[dtype]
        for name, dtype in case["columns"].items()
    }
    frame = pl.DataFrame(case["rows"], schema=schema, orient="row")
    source = DatasetRef(
        id="raw",
        engine="polars",
        materialization="memory",
        columns=[ColumnSpec(name=name, dtype=dtype) for name, dtype in case["columns"].items()],
        row_count=frame.height,
    ).with_handle(frame)
    step = StepSpec(id="out", operation=case["operation"], inputs=["raw"], params=case["params"])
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
        assert {c.name: c.dtype for c in result.columns} == case["expected_columns"]
        normalized = [
            [v.isoformat() if hasattr(v, "isoformat") else v for v in row]
            for row in result.handle.rows()
        ]
        assert normalized == case["expected_rows"]
        assert result.row_count == len(case["expected_rows"])
    assert frame.rows() == pl.DataFrame(case["rows"], schema=schema, orient="row").rows()


def test_polars_backend_does_not_import_or_convert_through_pandas():
    code = """
import importlib.abc, sys
class NoPandas(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pandas','numpy','pyarrow'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,NoPandas())
from gmldf.processing.polars import PolarsEngine
assert 'polars' not in sys.modules
import polars as pl
from gmldf.core.types import RunContext, RunIdentity, DatasetRef, ColumnSpec
from gmldf.core.config import StepSpec
engine=PolarsEngine()
context=RunContext(identity=RunIdentity(run_id='run',attempt_id='attempt',config_digest='sha256:'+'a'*64,code_version='test',environment={'python':'3.11'}),artifact_root='file:///tmp/run',allowed_capabilities=[c.id for c in engine.capabilities])
dataset=DatasetRef(id='raw',engine='polars',materialization='memory',columns=[ColumnSpec(name='x',dtype='int64')]).with_handle(pl.DataFrame({'x':[2,1]}))
result=engine.transform(dataset,[StepSpec(id='out',operation='sort',inputs=['raw'],params={'by':['x']})],context)
assert result.handle['x'].to_list()==[1,2]
assert not any(n.split('.')[0] in {'pandas','numpy','pyarrow'} for n in sys.modules)
"""
    response = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr
