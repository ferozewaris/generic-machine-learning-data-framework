"""Shared explicit CSV framing and null/date configuration; no backend import."""

import io
from typing import Annotated, Literal

from pydantic import Field

from gmldf.core.config import ConfigError, Spec, Text


class CSVOptions(Spec):
    encoding: Text
    delimiter: Annotated[str, Field(min_length=1, max_length=1)]
    null_values: list[str]
    date_formats: dict[str, Text] = Field(default_factory=dict)
    decimal: Literal[".", ","] = "."
    utc: bool = False


def validate_framing(encoding: str, delimiter: str, path_prefix: str) -> None:
    try:
        # Validate the text codec without opening the configured source.
        io.TextIOWrapper(io.BytesIO(), encoding=encoding).close()
    except (LookupError, ValueError) as cause:
        raise ConfigError(f"{path_prefix}.options.encoding", "unsupported_encoding") from cause
    if delimiter in {"\n", "\r", "\0", '"'}:
        raise ConfigError(f"{path_prefix}.options.delimiter", "unsupported_delimiter")


class CSVWriteOptions(Spec):
    encoding: Text
    delimiter: Annotated[str, Field(min_length=1, max_length=1)]
    null_value: str
    date_formats: dict[str, Text] = Field(default_factory=dict)
    decimal: Literal[".", ","] = "."
