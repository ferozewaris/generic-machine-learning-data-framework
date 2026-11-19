import subprocess
import sys

import pytest
from pydantic import ValidationError

from gmldf.automl.candidates.spark_ml import LinearParams


@pytest.mark.parametrize(
    "parameters",
    [
        {"maxIter": 0},
        {"maxIter": True},
        {"regParam": -1.0},
        {"elasticNetParam": 1.1},
        {"tol": 0.0},
        {"tol": float("nan")},
        {"solver": "anything"},
        {"family": "auto"},
    ],
)
def test_spark_ml_rejects_invalid_or_unverified_native_parameters(parameters):
    with pytest.raises(ValidationError):
        LinearParams.model_validate(parameters)


def test_spark_ml_provider_import_is_lazy():
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'pyspark','numpy','pandas','sklearn','scipy','pyarrow'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0,Block())
from gmldf.automl.candidates.spark_ml import CAPABILITIES
assert len(CAPABILITIES)==2
assert not any(name.split('.')[0] in {'pyspark','numpy','pandas','sklearn','scipy','pyarrow'} for name in sys.modules)
"""
    response = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert response.returncode == 0, response.stderr


@pytest.mark.parametrize(
    "task,algorithm",
    [
        ("classification", "pyspark.logistic_regression"),
        ("regression", "pyspark.linear_regression"),
    ],
)
def test_only_configured_spark_algorithm_gets_versioned_overridable_search_domain(task, algorithm):
    from gmldf.automl.default_spaces import resolve_search
    from gmldf.core.config import MLSpec

    spec = MLSpec.model_validate(
        {
            "task": task,
            "features": ["x"],
            "target": "y",
            "preprocessing": {"numeric": ["x"]},
            "algorithms": [
                {
                    "name": algorithm,
                    "parameters": {"maxIter": 20},
                    "search_space": {"regParam": [0.01, 0.2]},
                }
            ],
            "evaluation": {"metric": "accuracy" if task == "classification" else "mae"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0},
            "split": {
                "method": "stratified_holdout" if task == "classification" else "random_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )
    (domain,) = resolve_search(spec)
    assert domain.algorithm == algorithm and domain.defaults_version == algorithm + ".v1"
    assert domain.domain == {
        "regParam": [0.01, 0.2],
        "elasticNetParam": [0.0],
        "maxIter": [20],
        "tol": [1e-6],
    }


def test_native_spark_domain_validation_accepts_explicit_row_identity_without_importing_sdk():
    from gmldf.automl.default_spaces import resolve_search
    from gmldf.core.config import MLSpec

    values = {
        "task": "regression",
        "target": "y",
        "features": ["x"],
        "preprocessing": {"numeric": ["x"]},
        "algorithms": [{"name": "pyspark.linear_regression"}],
        "evaluation": {"metric": "mae"},
        "tuning": {"max_trials": 1, "timeout_seconds": 20.0},
        "split": {
            "method": "random_holdout",
            "row_id_column": "id",
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "seed": 42,
        },
    }
    spec = MLSpec.model_validate(values)
    (domain,) = resolve_search(spec, engine="spark")
    assert domain.algorithm == "pyspark.linear_regression"
    assert domain.defaults_version == "pyspark.linear_regression.v1"
    values["split"]["row_id_column"] = "x"
    from gmldf.core.config import ConfigError

    with pytest.raises(ConfigError):
        resolve_search(MLSpec.model_validate(values), engine="spark")
