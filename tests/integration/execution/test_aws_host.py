"""Public data/train invocation in an approved existing AWS host; no launcher."""

import hashlib
import json
import os
import runpy
from pathlib import Path
from uuid import uuid4

import pytest

from gmldf.core.artifact_limits import MAX_ARTIFACT_BYTES
from gmldf.core.config import load_config
from gmldf.data_io.s3 import parse_s3_uri

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("kind", ["data", "train"])
def test_existing_aws_host_public_execution_and_native_role(kind):
    prefix = "GMLDF_TEST_AWS_"
    required = (
        kind.upper() + "_CONFIG",
        "OUTPUT_ROOT",
        "RESULT_PREFIX",
        "REGION",
        "EXPECTED_ROLE_PREFIX",
        "HOST_ID",
    )
    if (
        os.environ.get(prefix + "HOST_APPROVED") != "1"
        or any(not os.environ.get(prefix + name) for name in required)
        or (kind == "train" and not os.environ.get(prefix + "ARTIFACT_PREFIX"))
    ):
        pytest.fail(
            "approved existing AWS host/role, scoped configs/S3 prefixes and durable output root required"
        )
    import boto3
    from botocore.config import Config

    session = boto3.Session(region_name=os.environ[prefix + "REGION"])
    credentials = session.get_credentials()
    assert credentials is not None and credentials.method in {
        "iam-role",
        "container-role",
        "assume-role-with-web-identity",
        "assume-role",
    }
    transport = Config(connect_timeout=10, read_timeout=10, retries={"total_max_attempts": 1})
    with session.client("sts", config=transport) as sts:
        identity = sts.get_caller_identity()
    assert identity["Arn"].startswith(os.environ[prefix + "EXPECTED_ROLE_PREFIX"])
    path = Path(os.environ[prefix + kind.upper() + "_CONFIG"])
    config = load_config(path)
    assert config.kind == kind and config.engine == "pandas"
    assert all(not connection.credential_refs for connection in config.connections.values())
    assert all(source.connector == "s3" for source in config.sources)
    assert all(
        output.connector == "s3"
        and output.mode == "error_if_exists"
        and output.location.startswith(os.environ[prefix + "RESULT_PREFIX"])
        for output in config.outputs
    )
    module = runpy.run_path(str(ROOT / "examples/environments/aws/run.py"))
    root = Path(os.environ[prefix + "OUTPUT_ROOT"])
    run_id = "aws_" + uuid4().hex
    result = module["run_workflow"](path, run_id=run_id, output_dir=root)
    assert result.status == "succeeded", result.model_dump_json()
    saved = json.loads((root / run_id / "result.json").read_text())
    assert (
        saved == result.model_dump(mode="json")
        and saved["identity"]["environment"]["boto3"] == "1.44.12"
    )
    assert result.writes and all(receipt.commit_status == "committed" for receipt in result.writes)
    (root / run_id / "host-evidence.json").write_text(
        json.dumps(
            {
                "operator_host_id": os.environ[prefix + "HOST_ID"],
                "role_arn": identity["Arn"],
                "credential_method": credentials.method,
                "environment": saved["identity"]["environment"],
            },
            sort_keys=True,
        )
    )
    if kind == "train":
        assert result.trials and result.artifacts
        checksums = {
            reference.version: reference.checksum
            for reference in result.artifacts
            if reference.kind == "model"
        }
        count = 0
        with (
            (root / run_id / "s3-artifacts.jsonl").open("x", encoding="utf-8") as ledger,
            session.client("s3", config=transport) as client,
        ):
            for receipt in module["publish_models"](
                result,
                output_dir=root,
                prefix=os.environ[prefix + "ARTIFACT_PREFIX"],
                region=os.environ[prefix + "REGION"],
                max_bytes=MAX_ARTIFACT_BYTES,
            ):
                ledger.write(receipt.model_dump_json() + "\n")
                ledger.flush()
                assert receipt.commit_status == "committed"
                bucket, key = parse_s3_uri(receipt.destination)
                metadata = client.head_object(Bucket=bucket, Key=key)
                assert metadata["ContentLength"] <= MAX_ARTIFACT_BYTES
                version = metadata.get("VersionId")
                pinned = (
                    {"VersionId": version}
                    if version and version != "null"
                    else {"IfMatch": metadata["ETag"]}
                )
                response = client.get_object(Bucket=bucket, Key=key, **pinned)
                try:
                    content = response["Body"].read(MAX_ARTIFACT_BYTES + 1)
                finally:
                    response["Body"].close()
                assert len(content) <= MAX_ARTIFACT_BYTES
                assert (
                    "sha256:" + hashlib.sha256(content).hexdigest()
                    == checksums[receipt.source_version]
                )
                count += 1
        assert count == len(checksums) and count > 0
