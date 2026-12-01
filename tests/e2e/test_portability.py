"""Compare artifacts from two caller-launched hosts; this test submits no workloads."""

import csv
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_user_launched_container_and_kubernetes_have_matching_durable_data_results():
    names = (
        "GMLDF_LOCAL_RESULT",
        "GMLDF_K8S_RESULT",
        "GMLDF_LOCAL_OUTPUT",
        "GMLDF_K8S_OUTPUT",
        "GMLDF_HOST_EVIDENCE",
    )
    missing = [name for name in names if name not in os.environ]
    assert not missing, "Provide caller-launched artifact paths: " + ", ".join(missing)
    local, cluster, local_output, cluster_output, evidence_path = [
        Path(os.environ[name]) for name in names
    ]
    results = [json.loads(path.read_text()) for path in (local, cluster)]
    assert all(result["status"] == "succeeded" for result in results)
    assert results[0]["identity"]["config_digest"] == results[1]["identity"]["config_digest"]
    assert results[0]["identity"]["code_version"] == results[1]["identity"]["code_version"]
    for result in results:
        assert result["training"] is None
        assert result["writes"] and all(
            write["commit_status"] == "committed" for write in result["writes"]
        )
    assert [write["row_count"] for write in results[0]["writes"]] == [
        write["row_count"] for write in results[1]["writes"]
    ]
    with local_output.open(newline="") as left, cluster_output.open(newline="") as right:
        assert list(csv.reader(left)) == list(csv.reader(right))
    evidence = json.loads(evidence_path.read_text())
    assert evidence["local_image_id"] == evidence["kubernetes_image_id"]
    assert evidence["local_image_id"].startswith("sha256:")
    assert all(
        evidence[key]
        for key in ("cluster_context", "namespace", "pod_uid", "architecture", "captured_at")
    )
