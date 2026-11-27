"""Versioned, bounded model bundles built solely from core contracts."""

import hashlib
import io
import json
from zipfile import ZIP_STORED, ZipFile

from pydantic import ValidationError

from gmldf.core.artifact_limits import MAX_METADATA_BYTES, MAX_PIPELINE_BYTES
from gmldf.core.config import Text
from gmldf.core.errors import FrameworkError
from gmldf.core.types import Checksum, Manifest, RunIdentity, SchemaVersion, TrainingResult


class BundleManifest(Manifest):
    schema_version: SchemaVersion = 1
    bundle_version: Text
    identity: RunIdentity
    training_result: TrainingResult
    checksums: dict[str, Checksum]


def checksum(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _json_bytes(value) -> bytes:
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(content) > MAX_METADATA_BYTES:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle.metadata")
    return content


def encode_bundle(result: TrainingResult, identity: RunIdentity, *, bundle_version: str) -> bytes:
    try:
        content = result.pipeline.content if result.pipeline is not None else None
        result = TrainingResult.model_validate_json(result.model_dump_json())
        identity = RunIdentity.model_validate_json(identity.model_dump_json())
        if (
            result.pipeline is None
            or content is None
            or not isinstance(content, bytes)
            or result.pipeline.checksum != checksum(content)
            or result.model.checksum != result.pipeline.checksum
            or result.model.producing_run_id != identity.run_id
            or any(
                reference is not None and reference.kind != "model"
                for reference in (result.model, result.evaluated_model, result.refit_model)
            )
        ):
            raise ValueError("complete_bound_pipeline_required")
        if len(content) > MAX_PIPELINE_BYTES:
            raise FrameworkError("RESOURCE_LIMIT", path="model.bundle.pipeline")
        files = {
            "pipeline.bin": content,
            "metrics.json": _json_bytes(result.assessment.model_dump(mode="json")),
            "trials.json": _json_bytes(
                {
                    "candidates": [record.model_dump(mode="json") for record in result.candidates],
                    "resolved_search": [
                        domain.model_dump(mode="json") for domain in result.resolved_search
                    ],
                }
            ),
        }
        manifest = BundleManifest(
            bundle_version=bundle_version,
            identity=identity,
            training_result=result,
            checksums={name: checksum(value) for name, value in files.items()},
        )
        files["manifest.json"] = _json_bytes(manifest.model_dump(mode="json"))
        with io.BytesIO() as stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
                for name, value in files.items():
                    archive.writestr(name, value)
            stream.seek(0)
            with ZipFile(stream) as archive:
                if len(archive.infolist()) != len(files) or set(archive.namelist()) != set(files):
                    raise ValueError("complete_bundle_required")
                for name, value in files.items():
                    info = archive.getinfo(name)
                    if info.file_size != len(value) or info.compress_type != ZIP_STORED:
                        raise ValueError("bundle_entry_mismatch")
                    with archive.open(name) as entry:
                        actual = "sha256:" + hashlib.file_digest(entry, "sha256").hexdigest()
                    if actual != checksum(value):
                        raise ValueError("bundle_entry_checksum_mismatch")
            return stream.getvalue()
    except (ValidationError, ValueError, TypeError, AttributeError) as cause:
        raise FrameworkError("DATA_INVALID", path="model.bundle") from cause
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="model.bundle") from cause


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate_json_key")
        value[key] = item
    return value


def decode_bundle(content: bytes) -> BundleManifest:
    """Decode the bounded v1 archive without extracting or deserializing a model."""
    import struct
    from zipfile import BadZipFile

    try:
        if not isinstance(content, bytes) or len(content) < 22:
            raise ValueError("bundle_bytes_required")
        if len(content) > MAX_PIPELINE_BYTES + 3 * MAX_METADATA_BYTES + 4096:
            raise FrameworkError("RESOURCE_LIMIT", path="model.bundle")
        # V1 uses four stored entries, no ZIP64/comment; bound parsing before ZipFile allocates.
        signature, disk, central_disk, entries_disk, entries, size, offset, comment = struct.unpack(
            "<4s4H2LH", content[-22:]
        )
        if (
            signature != b"PK\x05\x06"
            or disk != 0
            or central_disk != 0
            or entries_disk != 4
            or entries != 4
            or size > 4096
            or offset + size != len(content) - 22
            or comment != 0
        ):
            raise ValueError("v1_archive_structure_required")
        limits = {
            "pipeline.bin": MAX_PIPELINE_BYTES,
            "manifest.json": MAX_METADATA_BYTES,
            "metrics.json": MAX_METADATA_BYTES,
            "trials.json": MAX_METADATA_BYTES,
        }
        with ZipFile(io.BytesIO(content)) as archive:
            if len(archive.infolist()) != 4 or set(archive.namelist()) != set(limits):
                raise ValueError("complete_bundle_required")
            files = {}
            for info in archive.infolist():
                if (
                    info.compress_type != ZIP_STORED
                    or info.flag_bits & 1
                    or info.file_size != info.compress_size
                ):
                    raise ValueError("stored_unencrypted_entries_required")
                if info.file_size > limits[info.filename]:
                    raise FrameworkError("RESOURCE_LIMIT", path="model.bundle")
                files[info.filename] = archive.read(info)
        raw = files["manifest.json"]
        json.loads(raw, object_pairs_hook=_unique_object)
        manifest = BundleManifest.model_validate_json(raw)
        result = manifest.training_result
        if (
            set(manifest.checksums) != {"pipeline.bin", "metrics.json", "trials.json"}
            or any(checksum(files[name]) != value for name, value in manifest.checksums.items())
            or result.pipeline is None
            or result.pipeline.checksum != checksum(files["pipeline.bin"])
            or result.model.checksum != result.pipeline.checksum
            or result.model.producing_run_id != manifest.identity.run_id
            or any(
                reference is not None and reference.kind != "model"
                for reference in (result.model, result.evaluated_model, result.refit_model)
            )
            or files["metrics.json"] != _json_bytes(result.assessment.model_dump(mode="json"))
            or files["trials.json"]
            != _json_bytes(
                {
                    "candidates": [record.model_dump(mode="json") for record in result.candidates],
                    "resolved_search": [
                        domain.model_dump(mode="json") for domain in result.resolved_search
                    ],
                }
            )
        ):
            raise ValueError("bundle_evidence_mismatch")
        pipeline = result.pipeline.with_content(files["pipeline.bin"])
        return manifest.model_copy(
            update={"training_result": result.model_copy(update={"pipeline": pipeline})}
        )
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.bundle") from cause
    except (
        ValidationError,
        ValueError,
        TypeError,
        RecursionError,
        BadZipFile,
        OSError,
        RuntimeError,
        NotImplementedError,
        EOFError,
    ) as cause:
        raise FrameworkError("DATA_INVALID", path="model.bundle") from cause
