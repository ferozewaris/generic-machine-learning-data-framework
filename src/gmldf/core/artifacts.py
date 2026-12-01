"""Shared artifact-publication failure contract; no provider implementation imports."""

from urllib.parse import urlsplit

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, WriteReceipt


class SaveFailure(FrameworkError):
    """Publication failed; only a confirmed commit carries an immutable model reference."""

    def __init__(self, receipt: WriteReceipt, reference: ArtifactRef | None = None):
        receipt = WriteReceipt.model_validate_json(receipt.model_dump_json(warnings=False))
        if reference is not None:
            reference = ArtifactRef.model_validate_json(reference.model_dump_json(warnings=False))
        if reference is not None and (
            receipt.commit_status != "committed"
            or (
                reference.kind != "model"
                or urlsplit(reference.uri).scheme == "memory"
                or reference.uri != receipt.destination
            )
        ):
            raise ValueError("matching_confirmed_model_reference_required")
        self.receipt, self.reference = receipt, reference
        super().__init__(
            "OUTPUT_INCOMPLETE", path="model.bundle", retry_safety=receipt.retry_safety
        )
