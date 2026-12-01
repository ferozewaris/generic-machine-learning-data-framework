"""AWS example composition contracts; not proof of running on AWS."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunIdentity

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "examples/environments/aws/run.py"


def test_host_invocation_uses_normal_api_without_embedded_credentials(tmp_path, monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    calls = []

    def invoke(config, *, context):
        calls.append(context)
        return "result"

    monkeypatch.setitem(module["run_workflow"].__globals__, "run", invoke)
    assert module["run_workflow"]({}, run_id="aws_host", output_dir=tmp_path) == "result"
    assert calls[0].credential_resolver is None and calls[0].engine_session is None


def test_model_publication_checks_planned_capability_before_opening_bundle(tmp_path, monkeypatch):
    module = runpy.run_path(str(SCRIPT))

    def forbidden(*args, **kwargs):
        pytest.fail("unverified export opened a model")

    monkeypatch.setitem(module["publish_models"].__globals__, "read_artifact", forbidden)
    result = SimpleNamespace(
        status="succeeded",
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifacts=[SimpleNamespace(kind="model")],
    )
    with pytest.raises(FrameworkError) as error:
        list(
            module["publish_models"](
                result,
                output_dir=tmp_path,
                prefix="s3://approved-bucket/models",
                region="us-east-1",
                max_bytes=1000,
            )
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"


@pytest.mark.parametrize("outside", [False, True])
def test_model_export_reads_only_checksum_verified_native_run_bundles(
    tmp_path, monkeypatch, outside
):
    import hashlib
    from uuid import uuid4

    from gmldf.core.types import ArtifactRef, WriteReceipt

    module = runpy.run_path(str(SCRIPT))
    scope = tmp_path / "run"
    scope.mkdir()
    path = (tmp_path if outside else scope) / "model.gmldf"
    content = b"owned-opaque-bundle"
    path.write_bytes(content)
    reference = ArtifactRef(
        uri=path.as_uri(),
        version=uuid4().hex,
        kind="model",
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
        producing_run_id="run",
    )
    identity = RunIdentity(
        run_id="run",
        attempt_id="attempt",
        config_digest="sha256:" + "a" * 64,
        code_version="test",
        environment={"python": "3.11"},
    )
    result = SimpleNamespace(status="succeeded", identity=identity, artifacts=[reference])
    calls = []

    class Publisher:
        capabilities = (SimpleNamespace(id="s3_model_bundle_publish"),)

        def validate(self, context):
            pass

        def publish(self, connection, ref, payload, destination, context, *, max_bytes):
            calls.append((connection, ref, payload, destination))
            return WriteReceipt(
                output_id="model_bundle",
                destination=destination,
                mode="error_if_exists",
                commit_status="committed",
                commit_id="version",
            )

    monkeypatch.setitem(module["publish_models"].__globals__, "S3ArtifactPublisher", Publisher)
    exported = module["publish_models"](
        result,
        output_dir=tmp_path,
        prefix="s3://approved-bucket/models",
        region="us-east-1",
        max_bytes=1000,
    )
    if outside:
        with pytest.raises(FrameworkError):
            list(exported)
        assert not calls
    else:
        assert len(list(exported)) == 1
        assert calls[0][0].credential_refs == {} and calls[0][2] == content
        assert calls[0][3] == "s3://approved-bucket/models/run/" + reference.version + ".gmldf"


@pytest.mark.parametrize("name,kind", [("data", "data"), ("train", "train")])
def test_aws_templates_use_workload_identity_and_bounded_explicit_s3_io(name, kind):
    from gmldf.core.config import load_config

    config = load_config(ROOT / f"examples/environments/aws/{name}.yaml")
    assert config.kind == kind and config.engine == "pandas"
    assert all(not connection.credential_refs for connection in config.connections.values())
    assert all(
        spec.connector == "s3" and spec.options["max_bytes"] > 0
        for spec in (*config.sources, *config.outputs)
    )
