"""Credential-free absolute URI validation shared by config and result metadata."""

from typing import Annotated
from urllib.parse import urlsplit

from pydantic import AfterValidator, Field


def _safe_uri(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("credential_free_uri_required")
    if parsed.scheme in {"file", "models"}:
        valid = parsed.path.startswith("/") and not parsed.path.startswith("//")
        valid = valid and parsed.netloc in {"", "localhost"}
    else:
        valid = bool(parsed.scheme and parsed.hostname)
    if not valid or any(character.isspace() for character in value):
        raise ValueError("absolute_uri_required")
    return value


SafeURI = Annotated[str, Field(min_length=1), AfterValidator(_safe_uri)]
