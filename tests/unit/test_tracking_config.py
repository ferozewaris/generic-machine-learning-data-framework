from pathlib import Path

import pytest
import yaml

from gmldf.core.config import ConfigError, validate_config


def config():
    return yaml.safe_load(
        (Path(__file__).parents[2] / "examples/regression/workflow.yaml").read_text()
    )


def test_explicit_tracking_config_validates_offline_without_importing_mlflow():
    values = config()
    values["tracking"] = {
        "provider": "mlflow",
        "uri": "http://127.0.0.1:5000",
        "experiment": "generic",
        "mode": "required",
        "timeout_seconds": 10.0,
    }
    parsed = validate_config(values)
    assert parsed.tracking.provider == "mlflow" and parsed.tracking.mode == "required"
    assert parsed.tracking.uri == "http://127.0.0.1:5000"


@pytest.mark.parametrize("change", ["credentials", "no_mode", "data_workflow", "unknown_provider"])
def test_invalid_tracking_config_fails_offline(change):
    values = config()
    values["tracking"] = {
        "provider": "mlflow",
        "uri": "http://127.0.0.1:5000",
        "experiment": "generic",
        "mode": "required",
    }
    if change == "credentials":
        values["tracking"]["uri"] = "http://user:secret@127.0.0.1:5000"
    elif change == "no_mode":
        del values["tracking"]["mode"]
    elif change == "data_workflow":
        values["kind"] = "data"
        del values["ml"], values["input_dataset"]
        values["outputs"][0]["dataset"] = "raw"
    else:
        values["tracking"]["provider"] = "other"
    with pytest.raises(ConfigError):
        validate_config(values)
