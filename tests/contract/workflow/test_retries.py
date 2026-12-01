"""Local attempts never resume implicitly or turn ambiguous appends into retries."""

import shutil
from pathlib import Path

import pytest
import yaml

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError
from gmldf.execution.local import run_local

RECIPE = Path(__file__).parents[3] / "examples/data-only"


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "workflow.yaml"
    shutil.copy2(RECIPE / "workflow.yaml", path)
    return path


def test_failed_attempt_reservation_blocks_retry_even_after_source_is_repaired(
    config_path, monkeypatch
):
    from gmldf.data_io.csv import PandasCSVReader

    first = run_local(config_path, run_id="attempt", output_dir=Path("runs"))
    assert first.status == "failed"
    assert first.errors[0].code == "DATA_INVALID"
    shutil.copy2(RECIPE / "input.csv", config_path.parent / "input.csv")
    metadata = {path: path.read_bytes() for path in (config_path.parent / "runs/attempt").iterdir()}
    monkeypatch.setattr(
        PandasCSVReader, "read", lambda *args: pytest.fail("retry accessed repaired source")
    )
    with pytest.raises(ConfigError) as caught:
        run_local(config_path, run_id="attempt", output_dir=Path("runs"))
    assert caught.value.path == "run_id"
    assert {path: path.read_bytes() for path in metadata} == metadata
    assert not (config_path.parent / "runs/result.csv").exists()


def test_unsupported_append_cannot_retry_an_existing_ambiguous_destination(config_path):
    values = yaml.safe_load(config_path.read_text())
    values["outputs"][0]["mode"] = "append"
    config_path.write_text(yaml.safe_dump(values))
    destination = config_path.parent / "runs/result.csv"
    destination.parent.mkdir()
    destination.write_text("previous possibly committed rows\n")
    with pytest.raises(FrameworkError) as caught:
        run_local(config_path, run_id="append_retry", output_dir=Path("attempts"))
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert destination.read_text() == "previous possibly committed rows\n"
    assert not (config_path.parent / "attempts").exists()
    assert not (config_path.parent / "input.csv").exists()
