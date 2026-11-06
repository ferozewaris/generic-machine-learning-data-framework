# Local immutable model bundles

T021 verifies `gmldf.model_lifecycle.local.save(training_result, context)` for
core results with pandas prediction metadata in the local CPython3.11.18/macOS
arm64 profile. It needs `local_model_bundle_save` in the context capability
allowlist and a local file URI as `artifact_root`. No ML backend, AutoML search,
cloud SDK or MLflow import is needed to save already serialized pipeline bytes.
Naive/ARIMA producing serializers have local assessed-pipeline roundtrip evidence
from T019; public trusted loading remains T022.

The result must contain a `PipelinePayload` bound to actual checksum-verified
bytes. Its current model reference identifies those producer bytes and belongs
to the producing run. A JSON-restored, metadata-only result cannot be saved until
the provider supplies its verified bytes. The store revalidates the complete
result before writing; it does not fit, deserialize, change scores or mutate it.

Each save returns a new immutable `ArtifactRef` for a private-permission
`<version>.gmldf.zip` file. The four stored entries are:

- `manifest.json`: schema and bundle version, run/config/code/environment identity,
  complete training metadata, task/format/dependencies/preprocessing order,
  evaluated/refitted producer identities, signatures, fit cutoffs/provenance,
  selection/default domains, and checksums of the other entries.
- `pipeline.bin`: the entire provider-serialized fitted pipeline, including any
  learned preprocessing represented by that format. An empty preprocessing list
  explicitly denotes identity preprocessing.
- `metrics.json`: the original assessment attributed only to the evaluated model.
- `trials.json`: candidate records and resolved versioned search domains.

The returned reference checksums the whole archive. Its bundle version also
appears in the manifest. The embedded current-model reference identifies the
producer payload; it cannot contain its own archive checksum without a circular
hash. Trusted loading will map that current-model role to the returned archive
reference while retaining an already durable evaluated reference in a refit
bundle. Do not treat an embedded `memory://` producer URI as durable storage.
The caller retains the returned artifact reference. Evaluation predictions are
metadata here, not a persisted copy of raw data or a guarantee that an in-memory
prediction handle survives JSON restoration.

The encoder verifies all four entries, exact sizes and checksums before staging.
The store checks staged bytes again, then uses the same atomic, no-clobber file
publisher as data outputs. Concurrent name collisions fail, existing bundles
remain unchanged, and failures carry safe errors and truthful publication
receipts where available. No overwrite, automatic retry, multi-file transaction,
crash durability or artifact retention deletion is provided.

The current in-memory local encoder permits at most 256 MiB of serialized
pipeline and 16 MiB per metadata entry; larger bundles fail visibly before
filesystem changes. It uses stored ZIP entries, not compression. Peak memory
includes the pipeline, metadata and archive buffer. Large-model/streaming profiles
need their own implementation and evidence.

A checksum verifies integrity, not trust. This save capability does not authorize
executing pickle or loading files from arbitrary origins. The native forecasting
training workflow, trusted loader, optional full-data refit and CLI integration
remain unfinished.

```sh
.venv/bin/python -m pytest tests/contract/model_lifecycle/test_local_store.py -q
```
