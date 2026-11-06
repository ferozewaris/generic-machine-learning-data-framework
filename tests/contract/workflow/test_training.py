"""Contract fakes are confined here; production requires explicitly supplied providers."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from gmldf.core.capabilities import Capability
from gmldf.core.config import ConfigError, validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity
from gmldf.workflow.providers import ProviderSet


def capability(id, operation, **kwargs):
    return Capability(
        id=id, operation=operation, engine="pandas", profile="local", status="verified", **kwargs
    )


@pytest.fixture
def supplied(tmp_path):
    events = []

    def forbidden(*args, **kwargs):
        pytest.fail("preflight accessed data, fitted or saved a model")

    workflow = validate_config(
        {
            "schema_version": 1,
            "name": "training-contract",
            "kind": "train",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "input_dataset": "prepared",
            "sources": [{"id": "raw", "connector": "csv", "location": str(tmp_path / "input.csv")}],
            "steps": [
                {
                    "id": "prepared",
                    "operation": "select",
                    "inputs": ["raw"],
                    "params": {"columns": ["date", "value"]},
                }
            ],
            "outputs": [
                {
                    "id": "test_predictions",
                    "dataset": "ml.test_predictions",
                    "connector": "csv",
                    "location": str(tmp_path / "predictions.csv"),
                }
            ],
            "ml": {
                "task": "forecasting",
                "algorithms": [{"name": "naive.last"}],
                "evaluation": {"metric": "mae"},
                "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
                "time_column": "date",
                "target": "value",
                "frequency": "D",
                "horizon": 2,
                "split": {
                    "method": "temporal_holdout",
                    "train_end": "2024-01-06T00:00:00Z",
                    "validation_end": "2024-01-08T00:00:00Z",
                    "test_end": "2024-01-10T00:00:00Z",
                },
            },
        }
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        allowed_capabilities=["read", "write", "select", "fit", "save"],
    )
    reader = SimpleNamespace(
        capabilities=(capability("read", "read", connector="csv", format="csv"),),
        validate=lambda source, ctx: events.append("validate_source"),
        read=forbidden,
    )
    writer = SimpleNamespace(
        capabilities=(
            capability("write", "write", connector="csv", format="csv", mode="error_if_exists"),
        ),
        validate=lambda sink, ctx: events.append("validate_output"),
        write=forbidden,
    )
    processing = SimpleNamespace(
        capabilities=(capability("select", "select"),),
        validate_step=lambda step, ctx: events.append("validate_step"),
        transform=forbidden,
    )
    trainer = SimpleNamespace(
        capabilities=(capability("fit", "fit", task="forecasting", algorithm="naive.last"),),
        validate=lambda spec, ctx: events.append("validate_training"),
        train=forbidden,
    )
    lifecycle = SimpleNamespace(
        capabilities=(capability("save", "save"),),
        validate_save=lambda ctx: events.append("validate_save"),
        save=forbidden,
    )
    return workflow, context, reader, writer, processing, trainer, lifecycle, events


def provider_set(supplied, **changes):
    _, _, reader, writer, processing, trainer, lifecycle, _ = supplied
    return ProviderSet(
        **{
            "readers": {"csv": reader},
            "writers": {"csv": writer},
            "processing": processing,
            "trainer": trainer,
            "lifecycle": lifecycle,
            **changes,
        }
    )


def test_training_provider_preflight_validates_every_contract_without_execution(supplied):
    workflow, context, *_, events = supplied
    provider_set(supplied).validate(workflow, context)
    assert events == [
        "validate_training",
        "validate_save",
        "validate_source",
        "validate_step",
        "validate_output",
    ]


@pytest.mark.parametrize("missing", ["trainer", "lifecycle", "input_dataset"])
def test_missing_training_provider_or_named_input_rejects_before_data(supplied, missing):
    workflow, context, *_, events = supplied
    changes = {}
    if missing == "input_dataset":
        workflow = workflow.model_copy(update={"input_dataset": None})
    else:
        changes[missing] = None
    with pytest.raises((ConfigError, FrameworkError)) as caught:
        provider_set(supplied, **changes).validate(workflow, context)
    path = caught.value.path if isinstance(caught.value, ConfigError) else caught.value.error.path
    assert path == ("input_dataset" if missing == "input_dataset" else "providers." + missing)
    assert events == []


@pytest.mark.parametrize("invalid", ["training", "save"])
def test_provider_intent_failure_occurs_before_source_access(supplied, invalid):
    workflow, context, _, _, _, trainer, lifecycle, events = supplied

    def fail(*args):
        raise FrameworkError(
            "CAPABILITY_UNSUPPORTED", path="ml" if invalid == "training" else "artifact_root"
        )

    if invalid == "training":
        trainer.validate = fail
    else:
        lifecycle.validate_save = fail
    with pytest.raises(FrameworkError):
        provider_set(supplied).validate(workflow, context)
    assert "validate_source" not in events


def test_data_only_provider_validation_does_not_require_or_inspect_ml_providers(supplied):
    workflow, context, *_, events = supplied
    values = workflow.model_dump()
    values.update(kind="data", ml=None, input_dataset=None)
    values["outputs"][0]["dataset"] = "prepared"
    workflow = validate_config(values)
    provider_set(supplied, trainer=object(), lifecycle=object()).validate(workflow, context)
    assert events == ["validate_source", "validate_step", "validate_output"]


def test_provider_contract_imports_do_not_load_implementations_or_backends():
    script = """
import sys
from gmldf.automl.base import Trainer
from gmldf.model_lifecycle.base import ModelLifecycle
from gmldf.workflow.providers import ProviderSet
assert not any(name.split('.')[0] in {'pandas','numpy','statsmodels','sklearn','pyspark','mlflow'} for name in sys.modules)
assert not any(name.startswith(('gmldf.automl.search','gmldf.automl.assessment','gmldf.model_lifecycle.local','gmldf.execution')) for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=10
    )
    assert completed.returncode == 0, completed.stderr
