"""Opt-in real S3 opaque-copy gate; does not claim native model loading."""

import hashlib
import os
from uuid import uuid4

import pytest

from gmldf.core.config import ConnectionSpec
from gmldf.core.types import ArtifactRef, RunContext, RunIdentity
from gmldf.data_io.base import WriteFailure
from gmldf.data_io.s3 import S3Store, parse_s3_uri
from gmldf.data_io.s3_artifacts import publish_artifact

pytestmark = pytest.mark.integration


def test_real_checksum_bound_copy_and_existing_key_protection(tmp_path):
    if (
        os.environ.get("GMLDF_TEST_S3_ARTIFACT_APPROVED") != "1"
        or not os.environ.get("GMLDF_TEST_S3_ARTIFACT_PREFIX")
        or not os.environ.get("GMLDF_TEST_S3_REGION")
    ):
        pytest.fail("approved existing S3 artifact prefix, region and workload identity required")
    import boto3
    from botocore.config import Config

    uri = os.environ["GMLDF_TEST_S3_ARTIFACT_PREFIX"].rstrip("/") + "/" + uuid4().hex + ".gmldf"
    bucket, key = parse_s3_uri(uri)
    content = b"synthetic opaque artifact transfer acceptance"
    reference = ArtifactRef(
        uri=(tmp_path / "synthetic.gmldf").as_uri(),
        version=uuid4().hex,
        kind="model",
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
        producing_run_id="artifact_gate",
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="artifact_gate",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
    )
    client = boto3.client(
        "s3",
        region_name=os.environ["GMLDF_TEST_S3_REGION"],
        config=Config(connect_timeout=10, read_timeout=10, retries={"total_max_attempts": 1}),
    )
    store = S3Store(client)
    info = None
    try:
        receipt = publish_artifact(
            lambda *args, **kwargs: store,
            ConnectionSpec(),
            reference,
            content,
            uri,
            context,
            max_bytes=1000,
        )
        assert receipt.commit_status == "committed" and receipt.commit_id
        info = store.stat(uri)
        body = store.open(info, consistency="version" if info.version else "etag")
        try:
            assert body.body.read(1001) == content
        finally:
            body.body.close()
        with pytest.raises(WriteFailure) as error:
            publish_artifact(
                lambda *args, **kwargs: store,
                ConnectionSpec(),
                reference,
                content,
                uri,
                context,
                max_bytes=1000,
            )
        assert error.value.receipt.commit_status == "not_committed"
    finally:
        try:
            if info is not None:
                client.delete_object(
                    Bucket=bucket, Key=key, **({"VersionId": info.version} if info.version else {})
                )
        finally:
            client.close()
