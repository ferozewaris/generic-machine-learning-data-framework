import hashlib
import os

import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, RunContext, RunIdentity
from gmldf.model_lifecycle.trust import read_artifact


def inputs(tmp_path):
    root = tmp_path / "approved"
    root.mkdir()
    source = root / "model.bin"
    content = b"synthetic-model-content"
    source.write_bytes(content)
    reference = ArtifactRef(
        uri=source.as_uri(),
        version="v1",
        kind="model",
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
        producing_run_id="train",
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="read",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11.18"},
        ),
        artifact_root=tmp_path.as_uri(),
        trusted_artifact_roots=[root.as_uri()],
        allowed_capabilities=["local_model_bundle_load"],
    )
    return source, content, reference, context


def test_approved_local_artifact_is_read_as_exact_verified_bytes(tmp_path):
    source, content, reference, context = inputs(tmp_path)
    assert read_artifact(reference, context) == content
    assert source.read_bytes() == content


@pytest.mark.parametrize("denial", ["capability", "source_root"])
def test_denied_sources_are_not_opened_even_with_a_correct_checksum(tmp_path, monkeypatch, denial):
    _, _, reference, context = inputs(tmp_path)
    updates = (
        {"allowed_capabilities": []} if denial == "capability" else {"trusted_artifact_roots": []}
    )
    context = context.model_copy(update=updates)
    monkeypatch.setattr(
        os, "open", lambda *args, **kwargs: pytest.fail("unapproved artifact opened")
    )
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "POLICY_DENIED"


@pytest.mark.parametrize("escape", ["sibling", "symlink", "encoded_parent"])
def test_approved_root_cannot_authorize_other_paths(tmp_path, escape):
    source, content, reference, context = inputs(tmp_path)
    outside = tmp_path / "approved-other"
    outside.mkdir()
    target = outside / "model.bin"
    target.write_bytes(content)
    if escape == "symlink":
        source.unlink()
        source.symlink_to(target)
    elif escape == "encoded_parent":
        reference = reference.model_copy(
            update={"uri": source.parent.as_uri() + "/%2e%2e/approved-other/model.bin"}
        )
    else:
        reference = reference.model_copy(update={"uri": target.as_uri()})
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "POLICY_DENIED"


def test_checksum_mismatch_is_rejected_without_exposing_content(tmp_path):
    _, content, reference, context = inputs(tmp_path)
    reference = reference.model_copy(update={"checksum": "sha256:" + "b" * 64})
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert content.decode() not in str(caught.value)


def test_nonlocal_source_is_not_fetched(tmp_path, monkeypatch):
    _, _, reference, context = inputs(tmp_path)
    reference = reference.model_copy(update={"uri": "https://example.test/model"})
    monkeypatch.setattr(os, "open", lambda *args, **kwargs: pytest.fail("nonlocal source opened"))
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"


def test_special_file_rejects_without_blocking(tmp_path):
    source, _, reference, context = inputs(tmp_path)
    source.unlink()
    os.mkfifo(source)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "DATA_INVALID"


def test_artifact_size_is_bounded_before_reading_content(tmp_path, monkeypatch):
    from gmldf.model_lifecycle import trust

    _, _, reference, context = inputs(tmp_path)
    monkeypatch.setattr(trust, "MAX_ARTIFACT_BYTES", 4)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "RESOURCE_LIMIT"


def test_ancestor_symlink_swap_cannot_change_approved_source(tmp_path, monkeypatch):
    source, content, reference, context = inputs(tmp_path)
    nested = source.parent / "nested"
    nested.mkdir()
    source.rename(nested / source.name)
    reference = reference.model_copy(update={"uri": (nested / source.name).as_uri()})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / source.name).write_bytes(content)
    original = os.open
    swapped = []

    def swap(path, flags, *args, **kwargs):
        if path == "nested" and not swapped:
            nested.rename(nested.with_name("parked"))
            nested.symlink_to(outside, target_is_directory=True)
            swapped.append(True)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert swapped
    assert caught.value.error.code == "POLICY_DENIED"


def test_missing_descriptor_relative_open_support_is_a_capability_error(tmp_path, monkeypatch):
    _, _, reference, context = inputs(tmp_path)

    def unsupported(*args, **kwargs):
        raise NotImplementedError("descriptor-relative open unavailable")

    monkeypatch.setattr(os, "open", unsupported)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.error.path == "model.local_read"


@pytest.mark.parametrize("boundary", [ArtifactRef, RunContext])
def test_validation_memory_exhaustion_remains_a_safe_resource_failure(
    tmp_path, monkeypatch, boundary
):
    _, _, reference, context = inputs(tmp_path)

    def fail(*args, **kwargs):
        raise MemoryError("PRIVATE")

    monkeypatch.setattr(boundary, "model_dump_json", fail)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "RESOURCE_LIMIT"
    assert "PRIVATE" not in str(caught.value)


def test_checksum_memory_exhaustion_remains_a_safe_resource_failure(tmp_path, monkeypatch):
    from gmldf.model_lifecycle import trust

    _, _, reference, context = inputs(tmp_path)

    def fail(*args):
        raise MemoryError("PRIVATE")

    monkeypatch.setattr(trust, "checksum", fail)
    with pytest.raises(FrameworkError) as caught:
        read_artifact(reference, context)
    assert caught.value.error.code == "RESOURCE_LIMIT"
