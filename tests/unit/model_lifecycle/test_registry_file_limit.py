"""The SDK's size preflight must also withstand changed-content downloads."""

import subprocess
import sys
from pathlib import Path


def test_changed_content_is_kernel_bounded_and_worker_file_limit_is_restored(tmp_path):
    response = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "check"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert response.returncode == 0, response.stderr


def check():
    import errno
    import resource
    from types import SimpleNamespace

    from gmldf.core.types import ArtifactRef
    from gmldf.model_lifecycle import mlflow_registry as module

    run_id = "a" * 32
    checksum = "sha256:" + "b" * 64
    root = f"mlflow-artifacts:/1/{run_id}/artifacts"
    remote = "gmldf/" + "b" * 64 + ".gmldf.zip"
    version = SimpleNamespace(
        name="example",
        version="1",
        run_id=run_id,
        status="READY",
        source=f"{root}/{remote}",
        tags={
            "gmldf.checksum": checksum,
            "gmldf.bundle_version": "bundle",
            "gmldf.producing_run_id": "run",
        },
    )

    def changed_download(run, path, directory):
        destination = Path(directory) / "changed.zip"
        destination.write_bytes(b"x" * (1024 * 1024))
        return str(destination)

    client = SimpleNamespace(
        get_model_version=lambda *args: version,
        get_run=lambda *args: SimpleNamespace(info=SimpleNamespace(artifact_uri=root)),
        list_artifacts=lambda *args: [SimpleNamespace(path=remote, is_dir=False, file_size=1)],
        download_artifacts=changed_download,
    )
    module.worker_client = lambda spec: client
    spec = module.RegistrySpec(
        uri="http://127.0.0.1:5000",
        cache_root="file:///tmp/cache",
        trusted_models=["example"],
        max_artifact_bytes=1024,
    )
    reference = ArtifactRef(
        uri="models:/example/1",
        version="1",
        kind="model",
        checksum=checksum,
        producing_run_id="run",
    )
    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    try:
        module._download(spec, reference)
    except OSError as error:
        assert error.errno == errno.EFBIG
    else:
        raise AssertionError("Changed content exceeded its byte limit")
    assert resource.getrlimit(resource.RLIMIT_FSIZE) == before
    assert (Path.cwd() / "download/changed.zip").stat().st_size <= 1024


if __name__ == "__main__":
    check()
