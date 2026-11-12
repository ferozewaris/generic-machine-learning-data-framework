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

A publication error is always a failure, even if the atomic filesystem operation
already committed. `gmldf.model_lifecycle.base.SaveFailure` carries the validated
write receipt and an immutable `reference` only for a confirmed commit. A failed
write or uncertain publication carries no committed model reference. The store
does not infer success by checking whether a destination happens to exist.

Workflow reports retain these receipts in optional `RunResult.artifact_writes`,
separately from configured data-output `writes`. Confirmed references remain in
`artifacts`; a completed evaluated/refit result is retained when its publication
is confirmed. The run remains failed and dependent prediction outputs are skipped.
An uncertain refit preserves the earlier evaluated model without substituting it
as a successful requested refit. No automatic retry occurs. Empty artifact-write
receipts are omitted from JSON, preserving existing data-only reports.

Commit identifiers are provider-specific and need not equal content checksums.
The generic failure contract keeps those identities separate. The local filesystem
store specifically verifies its receipt checksum against the encoded bundle hash;
a confirmed physical write with unverified model integrity retains the receipt
without claiming a usable model reference. The shared core failure contract keeps
AutoML independent of lifecycle implementations. Direct trainer/refit callers also
receive publication receipts in `TrainingFailure.artifact_writes` and any known
completed model result.
