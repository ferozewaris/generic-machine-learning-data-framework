from types import SimpleNamespace

import pytest

from gmldf.core.capabilities import Capability
from gmldf.core.config import validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.types import (
    ArtifactRef,
    DatasetRef,
    PredictionResult,
    RunContext,
    RunIdentity,
    WriteReceipt,
)
from gmldf.workflow.providers import ProviderSet
from gmldf.workflow.runner import run


@pytest.fixture
def inference(tmp_path):
    events = []
    native = object()
    workflow = validate_config(
        {
            "schema_version": 1,
            "name": "inference",
            "kind": "infer",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "input_dataset": "future",
            "model": {"uri": "file:///approved/model.zip"},
            "sources": [
                {"id": "future", "connector": "csv", "location": str(tmp_path / "future.csv")}
            ],
            "steps": [],
            "outputs": [
                {
                    "id": "predictions",
                    "dataset": "ml.predictions",
                    "connector": "csv",
                    "location": str(tmp_path / "predictions.csv"),
                }
            ],
        }
    )
    reference = ArtifactRef(
        uri=workflow.model.uri,
        version="immutable",
        kind="model",
        checksum="sha256:" + "a" * 64,
        producing_run_id="training",
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="inference",
            attempt_id="attempt",
            config_digest="sha256:" + "b" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        trusted_artifact_roots=["file:///approved"],
        allowed_capabilities=["read", "write", "load", "predict"],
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

    def data(name):
        return DatasetRef(
            id=name, engine="pandas", columns=[], materialization="memory"
        ).with_handle(native)

    def resolve(uri, ctx):
        events.append("resolve")
        assert uri == workflow.model.uri
        return reference

    def predict(dataset):
        events.append("predict")
        assert dataset.id == "future" and dataset.handle is native
        return PredictionResult(model=reference, predictions=data("predictions"))

    predictor = SimpleNamespace(
        model=reference, feature_signature=(), validate_features=lambda data: data, predict=predict
    )

    def load(model, ctx):
        events.append("load")
        assert model == reference
        return predictor

    def read(source, ctx):
        events.append("read")
        return data(source.id)

    def write(dataset, sink, ctx):
        events.append("write")
        assert dataset.handle is native
        return WriteReceipt(
            output_id=sink.id,
            destination="file:///tmp/predictions.csv",
            mode=sink.mode,
            commit_status="committed",
        )

    def forbidden(*args):
        pytest.fail("inference fitted or saved a model")

    lifecycle = SimpleNamespace(
        capabilities=(cap("load", "load"), cap("predict", "predict")),
        validate_load=lambda spec, ctx: None,
        resolve=resolve,
        load=load,
        save=forbidden,
    )
    reader = SimpleNamespace(
        capabilities=(cap("read", "read", connector="csv", format="csv"),),
        validate=lambda *a: None,
        read=read,
    )
    writer = SimpleNamespace(
        capabilities=(
            cap("write", "write", connector="csv", format="csv", mode="error_if_exists"),
        ),
        validate=lambda *a: None,
        write=write,
    )
    providers = ProviderSet(
        readers={"csv": reader},
        writers={"csv": writer},
        processing=SimpleNamespace(capabilities=()),
        lifecycle=lifecycle,
        trainer=SimpleNamespace(train=forbidden),
    )
    return workflow, context, providers, reference, events


def test_inference_resolves_once_loads_before_data_and_never_fits(inference):
    workflow, context, providers, reference, events = inference
    result = run(workflow, context, providers)
    assert result.status == "succeeded"
    assert events == ["resolve", "load", "read", "predict", "write"]
    assert result.artifacts == [reference]
    assert result.training is None
    assert result.trials == []
    assert [stage.stage_id for stage in result.stages] == [
        "model_resolve",
        "model_load",
        "source_0",
        "prediction",
        "output_0",
    ]
    assert result.writes[0].commit_status == "committed"


@pytest.mark.parametrize("phase", ["resolve", "load", "read", "predict", "write"])
def test_required_inference_failure_preserves_truthful_stages_and_artifacts(inference, phase):
    workflow, context, providers, reference, events = inference

    def fail(*args):
        events.append("failed_" + phase)
        raise FrameworkError("EXECUTION_FAILED")

    if phase in {"resolve", "load"}:
        setattr(providers.lifecycle, phase, fail)
    elif phase == "read":
        providers.readers["csv"].read = fail
    elif phase == "write":
        providers.writers["csv"].write = fail
    else:
        predictor = providers.lifecycle.load(reference, context)
        events.clear()
        predictor.predict = fail
    result = run(workflow, context, providers)
    assert result.status == "failed"
    assert len(result.errors) == 1
    assert result.artifacts == ([] if phase == "resolve" else [reference])
    assert result.stages[-1].status == ("failed" if phase == "write" else "skipped")
    if phase in {"resolve", "load"}:
        assert "read" not in events
    if phase != "write":
        assert "write" not in events


@pytest.mark.parametrize("missing", ["input_dataset", "lifecycle"])
def test_inference_requires_named_input_and_load_provider_before_data(inference, missing):
    from dataclasses import replace

    workflow, context, providers, _, events = inference
    if missing == "input_dataset":
        workflow = workflow.model_copy(update={"input_dataset": None})
    else:
        providers = replace(providers, lifecycle=None)
    from gmldf.core.config import ConfigError

    with pytest.raises((ConfigError, FrameworkError)) as caught:
        run(workflow, context, providers)
    path = caught.value.path if isinstance(caught.value, ConfigError) else caught.value.error.path
    assert path == ("input_dataset" if missing == "input_dataset" else "providers.lifecycle")
    assert events == []


@pytest.mark.parametrize("when", ["before", "after_read"])
def test_inference_cancellation_exports_no_predictions_and_claims_no_running_work(inference, when):
    workflow, context, providers, reference, events = inference
    context = context.model_copy(update={"cancelled": lambda: when == "before" or "read" in events})
    result = run(workflow, context, providers)
    assert result.status == "cancelled"
    assert result.errors == []
    assert result.writes == []
    assert "predict" not in events and "write" not in events
    assert result.artifacts == ([] if when == "before" else [reference])
    assert result.stages[-1].status == "skipped"


@pytest.mark.parametrize(
    "invalid", ["reference", "predictor", "predictions", "engine", "cancellation"]
)
def test_invalid_provider_boundaries_fail_without_data_leak_or_false_cancellation(
    inference, invalid
):
    workflow, context, providers, reference, events = inference
    if invalid == "reference":
        providers.lifecycle.resolve = lambda *a: reference.model_copy(
            update={"uri": "file://user:SENTINEL@host/model.zip"}
        )
    elif invalid == "cancellation":
        context = context.model_copy(update={"cancelled": lambda: "false"})
    else:
        predictor = providers.lifecycle.load(reference, context)
        events.clear()
        foreign = reference.model_copy(update={"version": "foreign"})
        if invalid == "predictor":
            predictor.model = foreign
        else:
            original = predictor.predict

            def predict(data):
                value = original(data)
                if invalid == "predictions":
                    return value.model_copy(update={"model": foreign})
                return value.model_copy(
                    update={"predictions": value.predictions.model_copy(update={"engine": "spark"})}
                )

            predictor.predict = predict
    result = run(workflow, context, providers)
    assert result.status == "failed"
    assert result.errors[0].code == (
        "EXECUTION_FAILED" if invalid == "cancellation" else "DATA_INVALID"
    )
    assert result.writes == []
    assert "SENTINEL" not in result.model_dump_json()
    assert result.stages[-1].status == "skipped"
