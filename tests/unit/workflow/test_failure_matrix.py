"""Dependency outcomes use controlled providers; native fault boundaries have contracts."""

from types import SimpleNamespace

import pytest

from gmldf.core.capabilities import Capability
from gmldf.core.config import ConfigError, validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.types import DatasetRef, RunContext, RunIdentity, WriteReceipt
from gmldf.workflow.providers import ProviderSet
from gmldf.workflow.runner import run


@pytest.fixture
def graph():
    config = validate_config(
        {
            "schema_version": 1,
            "name": "failure-matrix",
            "kind": "data",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "sources": [
                {"id": f"raw{i}", "connector": "csv", "location": f"/input{i}.csv"}
                for i in range(2)
            ],
            "steps": [
                {
                    "id": f"prepared{i}",
                    "operation": "select",
                    "inputs": [f"raw{i}"],
                    "params": {"columns": ["x"]},
                }
                for i in range(2)
            ],
            "outputs": [
                {
                    "id": f"out{i}",
                    "dataset": f"prepared{i}",
                    "connector": "csv",
                    "location": f"/output{i}.csv",
                }
                for i in range(2)
            ],
        }
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///artifacts",
        allowed_capabilities=["read", "select", "write"],
    )
    return config, context


def providers(fault, events):
    def act(stage):
        events.append(stage)
        if stage == fault:
            raise FrameworkError("EXECUTION_FAILED")

    def data(name):
        return DatasetRef(
            id=name, engine="pandas", materialization="memory", columns=[]
        ).with_handle(object())

    def read(source, ctx):
        act("source_" + source.id[-1])
        return data(source.id)

    def transform(dataset, steps, ctx):
        act("step_" + steps[0].id[-1])
        return data(steps[0].id)

    def write(dataset, output, ctx):
        act("output_" + output.id[-1])
        return WriteReceipt(
            output_id=output.id,
            destination="file://" + output.location,
            mode=output.mode,
            commit_status="committed",
        )

    def cap(id, operation, **kwargs):
        return Capability(
            id=id,
            operation=operation,
            engine="pandas",
            profile="local",
            status="verified",
            **kwargs,
        )

    return ProviderSet(
        readers={
            "csv": SimpleNamespace(
                capabilities=(cap("read", "read", connector="csv", format="csv"),),
                validate=lambda *a: None,
                read=read,
            )
        },
        writers={
            "csv": SimpleNamespace(
                capabilities=(
                    cap("write", "write", connector="csv", format="csv", mode="error_if_exists"),
                ),
                validate=lambda *a: None,
                write=write,
            )
        },
        processing=SimpleNamespace(
            capabilities=(cap("select", "select"),),
            validate_step=lambda *a: None,
            transform=transform,
        ),
    )


@pytest.mark.parametrize(
    "fault, expected",
    [
        ("source_0", ["failed", "succeeded", "skipped", "succeeded", "skipped", "succeeded"]),
        ("source_1", ["succeeded", "failed", "succeeded", "skipped", "succeeded", "skipped"]),
        ("step_0", ["succeeded", "succeeded", "failed", "succeeded", "skipped", "succeeded"]),
        ("step_1", ["succeeded", "succeeded", "succeeded", "failed", "succeeded", "skipped"]),
        ("output_0", ["succeeded", "succeeded", "succeeded", "succeeded", "failed", "succeeded"]),
        ("output_1", ["succeeded", "succeeded", "succeeded", "succeeded", "succeeded", "failed"]),
    ],
)
def test_each_data_stage_failure_skips_only_dependants_and_never_retries(graph, fault, expected):
    config, context = graph
    events = []
    result = run(config, context, providers(fault, events))
    assert result.status == "failed"
    assert [stage.status for stage in result.stages] == expected
    assert len(result.errors) == 1 and result.errors[0].stage_id == fault
    assert events.count(fault) == 1
    successful = [f"out{i}" for i, status in enumerate(expected[-2:]) if status == "succeeded"]
    assert [receipt.output_id for receipt in result.writes] == successful
    assert all(receipt.commit_status == "committed" for receipt in result.writes)
    assert len(events) == len(set(events))


def test_unsupported_required_tracking_is_rejected_instead_of_ignored(graph):
    config, _ = graph
    values = config.model_dump()
    values["execution"]["tracking"] = {"required": True, "provider": "unavailable"}
    with pytest.raises(ConfigError) as caught:
        validate_config(values)
    assert caught.value.path == "execution.tracking"
