"""Shared byte ceilings for model bundles and configured materialization."""

MAX_PIPELINE_BYTES = 256 * 1024 * 1024
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_ARTIFACT_BYTES = MAX_PIPELINE_BYTES + 3 * MAX_METADATA_BYTES + 4096
