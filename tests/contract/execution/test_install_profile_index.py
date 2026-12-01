"""Every optional extra has an explicit install profile without overstating runtime support."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_profile_index_covers_extras_and_separates_runtime_blockers():
    index = json.loads((ROOT / "requirements/compatibility-index.json").read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = set(project["project"]["optional-dependencies"]) - {"dev"}
    assert set(index["profiles"]) == extras | {"base"}
    for name, profile in index["profiles"].items():
        assert profile["extras"] == ([] if name == "base" else [name])
        assert profile["runtime_support"] in {"verified_local", "candidate"}
        assert profile["constraints"] and all(
            (ROOT / path).is_file() for path in profile["constraints"]
        )
        assert profile["lock"].startswith("requirements/locks/")
        assert profile["evidence"]
    assert index["profiles"]["sqlserver"]["runtime_support"] == "candidate"
    assert index["profiles"]["spark"]["imports"] == ["pyspark"]
    assert index["profiles"]["delta"]["imports"] == ["delta"]
