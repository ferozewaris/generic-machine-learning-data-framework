"""In-host rejection of unsupported engine pairs without secret/data access."""

import os
from pathlib import Path

import pytest

from gmldf import HostContext, run
from gmldf.core.config import load_config
from gmldf.core.errors import FrameworkError

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("engine", ["spark", "polars", "duckdb"])
def test_unsupported_snowflake_engine_pair_rejects_in_existing_host(tmp_path, engine):
    if (
        os.environ.get("GMLDF_TEST_SNOWFLAKE_HOST_APPROVED") != "1"
        or not os.environ.get("SNOWFLAKE_HOST")
        or not os.environ.get("GMLDF_TEST_SNOWFLAKE_HOST_DATA_CONFIG")
    ):
        pytest.fail("approved existing Snowflake host and config required")
    config = load_config(Path(os.environ["GMLDF_TEST_SNOWFLAKE_HOST_DATA_CONFIG"]))
    config = config.model_copy(update={"engine": engine})

    def forbidden(reference):
        pytest.fail("unsupported pair resolved a credential")

    with pytest.raises(FrameworkError) as error:
        run(
            config, context=HostContext(output_dir=tmp_path / "runs", credential_resolver=forbidden)
        )
    assert error.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert not (tmp_path / "runs").exists()
