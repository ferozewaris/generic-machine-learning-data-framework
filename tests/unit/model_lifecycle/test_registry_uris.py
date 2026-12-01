import pytest
from pydantic import ValidationError

from gmldf.core.config import ConfigError
from gmldf.model_lifecycle.mlflow_registry import RegistrySpec, parse_model_uri


@pytest.mark.parametrize(
    "uri,expected",
    [
        ("models:/example@candidate", ("example", "candidate", None)),
        ("models:/catalog.schema.model/12", ("catalog.schema.model", None, "12")),
    ],
)
def test_registry_names_and_aliases_are_explicit(uri, expected):
    assert parse_model_uri(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "models:/example",
        "models:/example/latest",
        "models:/example/0",
        "models:/example/01",
        "models://other/example/1",
        "models:/../example/1",
        "models:/example@alias?token=secret",
        "models:/example%2Fother/1",
        "file:///tmp/model",
        "models:/example@alias/1",
    ],
)
def test_ambiguous_or_noncanonical_registry_uris_reject(uri):
    with pytest.raises(ConfigError):
        parse_model_uri(uri)


@pytest.mark.parametrize(
    "change", ["nonhttp", "credentials", "remote_cache", "duplicate", "invalid_name"]
)
def test_registry_requires_explicit_safe_host_cache_and_model_allowlist(change):
    values = {
        "uri": "http://127.0.0.1:5000",
        "cache_root": "file:///tmp/cache",
        "trusted_models": ["example"],
    }
    if change == "nonhttp":
        values["uri"] = "file:///tmp/mlruns"
    elif change == "credentials":
        values["uri"] = "http://user:password@127.0.0.1:5000"
    elif change == "remote_cache":
        values["cache_root"] = "s3://bucket/cache"
    elif change == "duplicate":
        values["trusted_models"] *= 2
    else:
        values["trusted_models"] = ["../example"]
    with pytest.raises(ValidationError):
        RegistrySpec.model_validate(values)
