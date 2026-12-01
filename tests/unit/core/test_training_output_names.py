import pytest

from gmldf.core.capabilities import Capability, CapabilityRegistry, preflight
from gmldf.core.config import ConfigError, validate_config
from gmldf.core.policy import Policy
from gmldf.core.types import RunContext, RunIdentity


def values():
    return {
        "schema_version": 1,
        "name": "clustering-output",
        "kind": "train",
        "engine": "pandas",
        "execution": {"profile": "local"},
        "input_dataset": "raw",
        "sources": [
            {
                "id": "raw",
                "connector": "csv",
                "location": "input.csv",
                "columns": {"record_id": "int64", "x": "float64", "y": "float64"},
            }
        ],
        "steps": [],
        "outputs": [
            {
                "id": "assignments",
                "dataset": "ml.assignments",
                "connector": "csv",
                "location": "assignments.csv",
            }
        ],
        "ml": {
            "task": "clustering",
            "features": ["x", "y"],
            "preprocessing": {"numeric": ["x", "y"]},
            "algorithms": [{"name": "sklearn.kmeans"}],
            "evaluation": {"metric": "silhouette"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "holdout_internal",
                "validation_fraction": 0.2,
                "seed": 42,
                "row_id_column": "record_id",
                "max_assessment_rows": 100,
            },
        },
    }


def test_clustering_outputs_have_explicit_assignments_alias_instead_of_a_test_claim():
    config = values()
    assert validate_config(config).outputs[0].dataset == "ml.assignments"
    config["outputs"][0]["dataset"] = "ml.test_predictions"
    with pytest.raises(ConfigError) as caught:
        validate_config(config)
    assert caught.value.path == "outputs.0.dataset"


@pytest.mark.parametrize(
    "task,algorithm,metric",
    [
        ("classification", "sklearn.dummy_classifier", "accuracy"),
        ("regression", "sklearn.dummy_regressor", "mae"),
        ("forecasting", "naive.last", "mae"),
    ],
)
def test_existing_supervised_and_forecast_output_alias_remains_unchanged(task, algorithm, metric):
    config = values()
    config["ml"].update(task=task, algorithms=[{"name": algorithm}], evaluation={"metric": metric})
    config["outputs"][0]["dataset"] = "ml.test_predictions"
    assert validate_config(config).outputs[0].dataset == "ml.test_predictions"


def test_transfer_assignment_output_preflight_requires_the_training_engine_writer():
    config = values()
    config["engine"] = "polars"
    config["ml"]["input_transfer"] = {
        "enabled": True,
        "source_engine": "polars",
        "target_engine": "pandas",
        "max_rows": 100,
        "max_bytes": 10000,
    }
    config = validate_config(config)
    declarations = [
        Capability(
            id="read",
            operation="read",
            engine="polars",
            profile="local",
            connector="csv",
            format="csv",
            status="verified",
        ),
        Capability(
            id="write",
            operation="write",
            engine="pandas",
            profile="local",
            connector="csv",
            format="csv",
            mode="error_if_exists",
            status="verified",
        ),
        Capability(
            id="fit",
            operation="fit",
            engine="pandas",
            profile="local",
            task="clustering",
            algorithm="sklearn.kmeans",
            status="verified",
        ),
        Capability(
            id="transfer",
            operation="transfer",
            engine="polars",
            target_engine="pandas",
            profile="local",
            status="verified",
        ),
        Capability(
            id="save", operation="save", engine="pandas", profile="local", status="verified"
        ),
    ]
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/run",
        allowed_capabilities=[c.id for c in declarations],
    )
    selected = preflight(config, context, CapabilityRegistry(declarations), Policy())
    assert next(c for c in selected if c.operation == "write").engine == "pandas"
