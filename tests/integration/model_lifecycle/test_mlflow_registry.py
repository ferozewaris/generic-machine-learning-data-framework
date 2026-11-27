from pathlib import Path

import pytest

from gmldf.core.errors import FrameworkError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def registered_models(tracking_server, tmp_path_factory):
    import shutil

    import pandas as pd
    import yaml
    from mlflow import MlflowClient

    from gmldf import HostContext, run
    from gmldf.core.types import RunContext
    from gmldf.model_lifecycle import local
    from gmldf.model_lifecycle.mlflow_registry import MLflowRegistry, RegistrySpec

    root = tmp_path_factory.mktemp("registered-models")
    cache = root / "cache"
    registry = MLflowRegistry(
        RegistrySpec(
            uri=tracking_server,
            cache_root=cache.as_uri(),
            trusted_models=["generic-model"],
        )
    )
    results, references, contexts = [], [], []
    recipe = Path(__file__).parents[3] / "examples/regression"
    for index in range(2):
        folder = root / str(index)
        folder.mkdir()
        for name in ("input.csv", "workflow.yaml", "inference.yaml", "features.csv"):
            if (recipe / name).exists():
                shutil.copy2(recipe / name, folder / name)
        if index:
            data = pd.read_csv(folder / "input.csv")
            data["value"] *= -1
            data.to_csv(folder / "input.csv", index=False)
        path = folder / "workflow.yaml"
        values = yaml.safe_load(path.read_text())
        values["ml"]["algorithms"] = [{"name": "sklearn.ridge"}]
        values["ml"]["tuning"]["max_trials"] = 1
        values["tracking"] = {
            "provider": "mlflow",
            "uri": tracking_server,
            "experiment": "registry",
            "mode": "required",
        }
        path.write_text(yaml.safe_dump(values))
        trained = run(
            path, context=HostContext(run_id=f"model_{index}", output_dir=folder / "runs")
        )
        assert trained.status == "succeeded", trained.errors
        context = RunContext(
            identity=trained.identity,
            artifact_root=(folder / "runs").as_uri(),
            trusted_artifact_roots=[root.as_uri()],
            allowed_capabilities=[c.id for c in local.capabilities]
            + ["local_pickle_load", "mlflow_model_register"],
        )
        registered = registry.register(
            "generic-model",
            trained.training.model,
            parent_run_id=trained.tracking.parent_run_id,
            context=context,
        )
        results.append(trained)
        references.append(registered)
        contexts.append(context)
    client = MlflowClient(tracking_uri=tracking_server)
    return root, registry, client, results, references, contexts


def test_registration_is_explicit_and_alias_resolution_stays_immutable(registered_models):
    from gmldf.core.types import DatasetRef
    from gmldf.model_lifecycle import local

    root, registry, client, results, versions, contexts = registered_models
    model = client.get_registered_model("generic-model")
    assert not model.aliases
    client.set_registered_model_alias("generic-model", "candidate", versions[0].version)
    pinned = registry.resolve("models:/generic-model@candidate", contexts[0])
    assert pinned == versions[0] and pinned.uri.endswith("/" + versions[0].version)
    client.set_registered_model_alias("generic-model", "candidate", versions[1].version)
    loaded = registry.load(pinned, contexts[0])
    expected = local.load(results[0].training.model, contexts[0])
    import pandas as pd

    features = DatasetRef(
        id="features",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=list(expected.feature_signature),
    ).with_handle(pd.DataFrame({"x": [-1.0, 0.0, 1.0], "segment": ["a", "b", "a"]}))
    assert loaded.model == pinned
    assert loaded.predict(features).predictions.handle.prediction.to_numpy() == pytest.approx(
        expected.predict(features).predictions.handle.prediction.to_numpy()
    )
    assert registry.resolve("models:/generic-model@candidate", contexts[0]) == versions[1]


def test_untrusted_registry_name_and_cache_fail_before_network(registered_models):
    root, registry, _, _, versions, contexts = registered_models
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        registry.resolve("models:/untrusted@candidate", contexts[0])
    untrusted = contexts[0].model_copy(update={"trusted_artifact_roots": []})
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        registry.load(versions[0], untrusted)


def test_missing_version_and_corrupt_registered_content_fail_without_loading(registered_models):
    _, registry, client, _, versions, contexts = registered_models
    with pytest.raises(FrameworkError):
        registry.resolve("models:/generic-model/999999", contexts[0])
    from gmldf.core.config import ModelSpec

    corrupted = versions[0].model_copy(update={"checksum": "sha256:" + "0" * 64})
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        registry.load(corrupted, contexts[0])
    registry.validate_load(ModelSpec(uri=versions[0].uri), contexts[0])


def test_registered_artifact_size_limit_rejects_before_materialization(registered_models):
    from gmldf.model_lifecycle.mlflow_registry import MLflowRegistry

    _, registry, _, _, versions, contexts = registered_models
    bounded = MLflowRegistry(registry.spec.model_copy(update={"max_artifact_bytes": 32}))
    with pytest.raises(FrameworkError, match="RESOURCE_LIMIT"):
        bounded.load(versions[0], contexts[0])


def test_corrupt_remote_bundle_is_rejected_before_native_deserialization(
    registered_models, tmp_path
):
    root, registry, client, results, _, contexts = registered_models
    original = results[0]
    experiment_id = client.get_run(original.tracking.parent_run_id).info.experiment_id
    parent = client.create_run(experiment_id, tags={"gmldf.run_id": original.identity.run_id})
    reference = registry.register(
        "generic-model",
        original.training.model,
        parent_run_id=parent.info.run_id,
        context=contexts[0],
    )
    corrupted = tmp_path / f"{reference.checksum.removeprefix('sha256:')}.gmldf.zip"
    corrupted.write_bytes(b"corrupt bundle")
    client.log_artifact(parent.info.run_id, str(corrupted), artifact_path="gmldf")
    with pytest.raises(FrameworkError, match="DATA_INVALID") as caught:
        registry.load(reference, contexts[0])
    assert caught.value.error.path == "model.checksum"
    client.set_terminated(parent.info.run_id, status="FINISHED")


def test_registration_requires_separate_explicit_capability(registered_models):
    _, registry, _, results, _, contexts = registered_models
    denied = contexts[0].model_copy(
        update={
            "allowed_capabilities": [
                c for c in contexts[0].allowed_capabilities if c != "mlflow_model_register"
            ]
        }
    )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        registry.register(
            "generic-model",
            results[0].training.model,
            parent_run_id=results[0].tracking.parent_run_id,
            context=denied,
        )
