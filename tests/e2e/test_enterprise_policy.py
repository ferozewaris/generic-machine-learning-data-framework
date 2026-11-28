"""Public invocation with host-owned policy and reusable, synthetic configuration."""

import json
from pathlib import Path

import pytest
import yaml

from gmldf import HostContext, run
from gmldf.core.config import validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.policy import Policy
from gmldf.core.secrets import public_error
from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter

REPO = Path(__file__).resolve().parents[2]


def template(tmp_path):
    config = yaml.safe_load((REPO / "examples/enterprise/workflow.yaml").read_text())
    policy = Policy.model_validate(
        yaml.safe_load((REPO / "examples/enterprise/policy.yaml").read_text())
    )
    source = tmp_path / "input.csv"
    source.write_text("record_id,amount,category\nb,2.5,beta\na,1.25,alpha\nc,NULL,beta\n")
    config["sources"][0]["location"] = str(source)
    config["outputs"][0]["location"] = str(tmp_path / "result.csv")
    return config, policy


def test_allowed_template_runs_without_customer_code_copies(tmp_path):
    config, policy = template(tmp_path)
    result = run(
        config, context=HostContext(base_dir=tmp_path, output_dir=tmp_path / "runs", policy=policy)
    )
    assert result.status == "succeeded"
    assert result.writes[0].commit_status == "committed"
    assert (tmp_path / "result.csv").read_text() == "record_id,amount\na,1.25\nb,2.5\nc,NULL\n"


@pytest.mark.parametrize(
    "restriction",
    [{"operations": []}, {"sources": []}, {"outputs": []}, {"profiles": []}, {"output_ids": []}],
)
def test_restrictions_fail_before_business_io_and_emit_safe_audit(
    tmp_path, monkeypatch, restriction
):
    config, policy = template(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("denied workflow accessed business data")

    monkeypatch.setattr(PandasCSVReader, "read", forbidden)
    monkeypatch.setattr(PandasCSVWriter, "write", forbidden)
    with pytest.raises(FrameworkError) as error:
        run(
            config,
            context=HostContext(
                base_dir=tmp_path,
                output_dir=tmp_path / "runs",
                policy=policy.model_copy(update=restriction),
                credential_resolver=forbidden,
            ),
        )
    audit = json.loads(public_error(error.value).model_dump_json())
    assert audit["code"] == "POLICY_DENIED"
    assert not (tmp_path / "result.csv").exists() and not (tmp_path / "runs").exists()
    assert str(tmp_path) not in json.dumps(audit)


def test_environment_connection_binding_is_config_only_and_never_resolves_secrets_offline(tmp_path):
    config, policy = template(tmp_path)
    config["sources"][0].update(
        connector="s3",
        format="csv",
        connection="environment",
        location="s3://approved-test-bucket/input.csv",
        options={
            "max_rows": 10,
            "max_bytes": 100000,
            "format_options": config["sources"][0]["options"],
        },
    )
    config["connections"] = {
        "environment": {
            "options": {"region_name": "us-east-1"},
            "credential_refs": {
                "access_key_id": "environment_key",
                "secret_access_key": "environment_secret",
            },
        }
    }
    workflow = validate_config(config)
    assert workflow.sources[0].connection == "environment"
    assert (
        workflow.connections["environment"].credential_refs["secret_access_key"]
        == "environment_secret"
    )

    def forbidden(reference):
        pytest.fail("denied environment resolved a secret")

    with pytest.raises(FrameworkError) as denied:
        run(
            config,
            context=HostContext(
                base_dir=tmp_path,
                output_dir=tmp_path / "runs",
                policy=policy,
                credential_resolver=forbidden,
            ),
        )
    assert denied.value.error.code == "POLICY_DENIED"
    assert "environment_secret" not in public_error(denied.value).model_dump_json()
