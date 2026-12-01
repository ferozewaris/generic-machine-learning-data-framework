from pathlib import Path

import pytest
import yaml

from gmldf.core.config import ConfigError, validate_config


def config():
    value = yaml.safe_load(
        (Path(__file__).parents[2] / "examples/regression/inference.yaml").read_text()
    )
    value["model"]["uri"] = "models:/example@candidate"
    value["registry"] = {
        "uri": "http://127.0.0.1:5000",
        "cache_root": "file:///tmp/registry-cache",
        "trusted_models": ["example"],
        "timeout_seconds": 10.0,
        "max_artifact_bytes": 1000000,
    }
    return value


def test_registry_config_is_validated_offline_and_does_not_change_model_selection():
    value = validate_config(config())
    assert value.registry.trusted_models == ["example"]
    assert value.registry.max_artifact_bytes == 1000000
    assert value.model.uri == "models:/example@candidate"


@pytest.mark.parametrize(
    "change", ["unsafe_uri", "bad_cache", "no_trust", "oversize", "wrong_kind"]
)
def test_invalid_registry_config_rejects_offline(change):
    value = config()
    if change == "unsafe_uri":
        value["registry"]["uri"] = "https://user:secret@example.com"
    elif change == "bad_cache":
        value["registry"]["cache_root"] = "s3://bucket/cache"
    elif change == "no_trust":
        value["registry"]["trusted_models"] = []
    elif change == "oversize":
        value["registry"]["max_artifact_bytes"] = 2**40
    else:
        value["kind"] = "data"
        del value["model"], value["input_dataset"]
        value["outputs"][0]["dataset"] = "features"
    with pytest.raises(ConfigError):
        validate_config(value)
