"""Telemetry shares safe provenance contracts with public run manifests."""

import pytest
from pydantic import ValidationError

from gmldf.core.types import RunIdentity, RunResult


def identity(**updates):
    return RunIdentity(
        **{
            "run_id": "run",
            "attempt_id": "attempt",
            "config_digest": "sha256:" + "a" * 64,
            "code_version": "test",
            "environment": {"python": "3.11.18"},
            **updates,
        }
    )


def test_identity_redacts_credentials_and_credential_urls_before_public_manifests():
    value = identity(
        code_version="https://user:SENTINEL@host/code",
        environment={
            "python": "3.11.18",
            "access_token": "SENTINEL",
            "endpoint": "https://host/?token=SENTINEL",
        },
    )
    report = RunResult(identity=value, status="pending")
    assert "SENTINEL" not in report.model_dump_json()
    assert report.identity.code_version == "[REDACTED]"
    assert report.identity.environment["python"] == "3.11.18"
    assert report.identity.environment["access_token"] == "[REDACTED]"
    assert report.identity.environment["endpoint"] == "[REDACTED]"


def test_copied_identity_metadata_is_revalidated_before_manifest_output():
    value = identity().model_copy(update={"environment": {"password": "SENTINEL"}})
    report = RunResult(identity=value, status="pending")
    assert "SENTINEL" not in report.model_dump_json()
    assert report.identity.environment == {"password": "[REDACTED]"}


def test_identity_redaction_does_not_accept_or_stringify_unknown_metadata_objects():
    class Untrusted:
        def __str__(self):
            pytest.fail("identity stringified an unknown object")

        def __repr__(self):
            pytest.fail("identity represented an unknown object")

    with pytest.raises(ValidationError):
        identity(environment={"python": Untrusted()})


@pytest.mark.parametrize("key", ["password?scope", "ACCESS_TOKEN#purpose"])
def test_masked_identity_key_cannot_hide_a_secret_value_from_classification(key):
    report = RunResult(identity=identity(environment={key: "SENTINEL"}), status="pending")
    assert "SENTINEL" not in report.model_dump_json()
    assert list(report.identity.environment.values()) == ["[REDACTED]"]
