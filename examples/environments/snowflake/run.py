"""Normal library invocation inside an existing Snowflake service container."""

from functools import partial
from pathlib import Path

from gmldf import HostContext, run
from gmldf.core.errors import FrameworkError


def read_service_token(reference, *, token_path):
    if reference != "snowflake_service_token":
        raise FrameworkError("POLICY_DENIED", path="credential_refs")
    try:
        with Path(token_path).open("rb") as stream:
            raw = stream.read(65537)
        token = raw.decode("ascii").strip()
        if not token or len(raw) > 65536 or any(not 33 <= ord(char) <= 126 for char in token):
            raise ValueError("invalid_service_token")
    except (OSError, UnicodeError, ValueError) as cause:
        raise FrameworkError("AUTH_FAILED", path="credential_refs") from cause
    return token


def run_workflow(config, *, run_id, output_dir, token_path=Path("/snowflake/session/token")):
    return run(
        config,
        context=HostContext(
            run_id=run_id,
            output_dir=output_dir,
            credential_resolver=partial(read_service_token, token_path=token_path),
        ),
    )
