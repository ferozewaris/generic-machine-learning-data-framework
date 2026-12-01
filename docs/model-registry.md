# Explicit MLflow model registration and pinned inference

The optional `gmldf[mlflow]` extra supports framework bundles in a caller-provided
MLflow registry. Registration is a separate Python operation. Training/tracking
never register, promote, change aliases, deploy, or serve a model automatically.
Use the dependency-clean client/server setup in [tracking](mlflow-tracking.md).

For inference, add an explicit registry profile and model selector:

```yaml
kind: infer
engine: pandas
execution:
  profile: local
model:
  uri: models:/generic-model@candidate
registry:
  uri: http://127.0.0.1:5000
  cache_root: file:///absolute/approved/cache
  trusted_models: [generic-model]
  timeout_seconds: 30.0
  max_artifact_bytes: 268435456
```

Retain the ordinary named feature source and prediction output sections from an
inference recipe. Model names may contain letters, digits, dots, underscores and
hyphens, starting with a letter. Select an explicit alias (`@candidate`) or a
canonical positive numeric version (`/12`); there is no implicit latest model.
The configured model name must appear in `trusted_models`.

```sh
python -m gmldf run --config inference.yaml --run-id registry-inference \
  --output-dir runs --trusted-artifact-root /absolute/approved/cache \
  --allow-pickle
```

For Python, provide the same cache-root approval and any executable-serializer
permission through `HostContext`. Pickle permission is separate from registry
access and is required for sklearn/XGBoost/ARIMA bundles. JSON-only serializers
retain their existing permission requirements.

Resolution runs once, before business input reads. The returned immutable
`models:/name/version` reference includes its checksum and producing run.
`RunResult.model_resolution` records the requested selector and resolved reference;
that reference also appears in `artifacts` and prediction provenance. Loading uses
the pinned version, never another alias lookup. An alias change during the run
therefore cannot switch the model being used.

The provider verifies ready-version metadata, the framework bundle source,
checksum, bundle identity, trusted cache root, native format/dependencies and
serializer permission. Missing, corrupt or untrusted versions fail before
prediction. Native loading/prediction reuse the existing no-fit pipeline loaders.
Registry inference needs only its approved cache, not the training host's local
artifact paths. The cache uses immutable checksum-based filenames and does not
replace corrupt entries automatically.

Downloads are size-preflighted and run in owned workers. A worker-local OS file
size limit also bounds content that changes after preflight; local reads remain
bounded and checksummed. The soft limit is restored before returning IPC data.
The configured deadline/cancellation stops owned work and removes its private
staging directory. The default artifact ceiling is 256 MiB, configurable up to
the shared bundle ceiling. A failed operation can leave previously committed
remote registry artifacts/versions; there is no blind automatic registration retry.

Register a successful training result explicitly:

```python
from pathlib import Path
from gmldf.core.types import RunContext
from gmldf.model_lifecycle.mlflow_registry import MLflowRegistry, RegistrySpec

source_root = Path('/absolute/training/run')
cache_root = Path('/absolute/approved/cache')
registry = MLflowRegistry(RegistrySpec(
    uri='http://127.0.0.1:5000',
    cache_root=cache_root.as_uri(),
    trusted_models=['generic-model'],
))
context = RunContext(
    identity=training_run.identity,
    artifact_root=source_root.as_uri(),
    trusted_artifact_roots=[source_root.as_uri(), cache_root.as_uri()],
    allowed_capabilities=['local_model_bundle_load', 'mlflow_model_register'],
)
registered = registry.register(
    'generic-model', training_run.training.model,
    parent_run_id=training_run.tracking.parent_run_id,
    context=context,
)
```

Here `training_run` is a successful `gmldf.run` result with required tracking.
Choose the evaluated or refitted reference explicitly when registering a different
role. Registration reads approved opaque bundle bytes without fitting or native
deserialization. Its `mlflow_model_register` capability is separate and is not
granted by the inference provider. The parent tracking run must belong to the
bundle's producing run. Alias management remains the caller's explicit action.

The verified profile is MLflow3.18.0 skinny client + separate server,
CPython3.11/macOS arm64, pandas and the pinned sklearn profile. Real tests use
Ridge bundles, Python and CLI inference, mid-run alias changes, corrupt service
bytes, trust/registration denial and size limits. Other platform/engine profiles
remain unsupported until their own evidence exists; native Spark registry
inference is not declared by this provider. Only framework bundles with matching
registry metadata are accepted, not arbitrary MLflow model flavors.

Verification uses the same explicit server interpreter as the tracking tests:

```sh
GMLDF_TEST_MLFLOW_SERVER_PYTHON=/path/to/server/bin/python \
  /path/to/client/bin/python -m pytest \
  tests/integration/model_lifecycle/test_mlflow_registry.py -m integration -q
```
