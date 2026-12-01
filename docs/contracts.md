# Core metadata contracts

`gmldf.core.types` contains strict metadata models; serialize with `model_dump_json()` and restore with the concrete model's `model_validate_json()`. Extra fields and opaque compute/model handles are rejected. A provider may return a DatasetRef copy bound to an opaque native handle with `with_handle(handle)`. The `handle` property is private process-local storage, excluded from JSON and representations; metadata-only references restore with `handle is None`. No dataframe operations or conversions are exposed by this binding.

- `DatasetRef`: dataset id, engine, ordered column name/type/nullability, materialization kind, optional source URI/version and known row count (`null` means unknown).
- `ArtifactRef`: credential-free URI, immutable version, kind, manifest schema version, SHA-256 checksum and producing run. Integrity does not establish trust; loading must enforce trust separately.
- `TrainingResult`: candidate records, resolved search domains/default versions, metric direction and validation/test scores attributed to `evaluated_model`, feature signature, predictions and fit-data provenance. `model` is the evaluated reference unless a distinct `refit_model` and its own fit-data record are supplied. Evaluation never becomes a score measured on the refitted model.
- `PredictionResult`: the exact model reference and prediction dataset metadata.

URIs in public metadata must be absolute: `file:///...`, `models:/...`, or a scheme with a hostname. They must contain no whitespace, userinfo, query or fragment. Convert local paths with `Path.as_uri()`. Pass credentials through runtime credential references, not URIs. Model parameters, column names, source versions and other metadata must not contain secrets or raw sensitive records.

`gmldf.core.errors.FrameworkError` carries an `ErrorInfo` for public output: an allowlisted code/message, optional bounded field path/stage id, and retry safety (`never`, `safe`, `unknown`). Chain the internal exception with `raise ... from cause` for internal diagnosis. Public reports/logs serialize `error.error`, never internal traceback chains or arbitrary exception strings. Default retry safety is `never`.

These contracts describe metadata, not working I/O, fitting or persistence implementations. No artifact trust or backend compatibility is established by creating a reference.

`RunIdentity` records run/attempt ids, a SHA-256 digest of the redacted config, code version and environment versions. `RunContext` adds a credential-free artifact root, optional UTC deadline and allowed capability ids. Its credential resolver, cancellation predicate and event recorder are process-local callables; JSON and `repr` omit them. Restoring JSON restores metadata only; the caller supplies callbacks in the current process. Empty allowed capabilities authorize no work.

`RunResult` is the run receipt. Pending/running states carry no terminal time/reason; running requires a start time. Terminal states require start/end times and a controlled reason, with no negative durations. Failed runs require safe errors. Successful runs cannot include failed/skipped/cancelled stages or incomplete writes. `StageRecord` and `RunEvent` distinguish failed and skipped work and keep failure/error states consistent. Timestamps require a timezone and normalize to UTC.

`WriteReceipt` records destination, mode, committed/not-committed/unknown outcome, row count when known, optional source version and independent output commit id. An uncertain commit cannot be declared retry-safe. Receipts describe individual outputs, not a cross-output transaction. These types do not implement scheduling, cancellation, retries or persistence; providers and workflow implement those behaviors in subsequent tasks.

`gmldf.core.secrets.Credentials(connection, resolver)` performs no lookup on construction. Providers call `resolve()` only when access is required. Returned `Secret` wrappers hide values in representations; use `reveal()` only at the driver boundary. Resolver failures become `AUTH_FAILED` with an internal cause. Never log resolved driver arguments.

Use `public_error(exception)` for reports and events. Unknown external exceptions become a controlled execution error without stringifying them or traversing causes. `redact()` is a defensive diagnostic copy for known credential values, sensitive mapping keys and credential-bearing URLs; it also replaces opaque/non-finite/cyclic values. It is not permission to log raw data, arbitrary provider exception text or context contents. Public metadata must be constructed from approved fields.

`CapabilityRequest` names an exact operation, processing/training engine, current-host profile, optional connector/format/write mode, task/algorithm and transfer target. `Capability` adds a unique id, planned/verified/unsupported status and exact dependency versions with an installation extra. `CapabilityRegistry` rejects duplicate ids/keys. Only verified exact declarations match; missing combinations fail. It checks installed distribution metadata without importing backend modules. Missing/mismatched dependencies include a safe `dependency` hint with package/version/extra/reason; install the declared extra with `python -m pip install 'gmldf[EXTRA]'` in the selected host and check its documented profile. No runtime package installation is performed.

`preflight(workflow, context, registry, policy)` builds all requested read/step/write/fit/predict/transfer capabilities, checks policy, then checks declarations and context capability ids. It performs no provider or credential access. Enabled transfers must originate in the selected processing engine; fitting is checked on the declared target engine. Fixed CSV/Parquet/Delta connector names identify their format; object-store formats remain explicit. Only configured algorithms are checked.

`Policy` optionally restricts source connectors, all operation classes, output connectors/ids, current-host profiles, and exact artifact-root URIs. `None` imposes no restriction for that dimension; an empty list denies all. Independently, the context capability allowlist defaults to empty and denies all work. These checks complement platform permissions. Call through preflight so the complete canonical operations list is checked. Local CSV supplies `pandas_csv_read`, `pandas_csv_write_new`, and `pandas_csv_write_overwrite`; the initial pandas engine supplies `pandas_select`, `pandas_cast`, and `pandas_sort` for the pinned local profile. Other contract-test fake declarations establish preflight semantics, not backend compatibility.

The atomic local publisher reports committed row counts only when publication is known. `WriteFailure.receipt` preserves per-output commit state, including a known commit followed by finalization failure. It does not retry uncertain writes or advertise crash durability.

`CandidateRecord` additionally carries an optional defaults version and seed, nonnegative fit count/duration and SHA-256 split identity. `None` means accounting is unknown; zero fits is explicit. These fields report initiated fits separately from later selected-model/refit operations. A split identity binds declared partition metadata and source provenance when available; it is not a snapshot guarantee for unversioned inputs.

`PipelinePayload` records task, serializer format, selected trial id, exact dependency
versions, explicit preprocessing order (empty means identity), and a content checksum.
`with_content(bytes)` checks SHA-256 and binds immutable serialized pipeline bytes
privately; JSON and representations omit them. JSON restoration requires a store
to supply and verify the bytes again. Optional `TrainingResult.pipeline` preserves
older metadata-only results; when present its selected id must identify exactly one
successful candidate with the reported validation score. It does not establish
artifact trust or implement deserialization. The local store rejects metadata-only results without an actual bound pipeline.

`RunContext.artifact_saver` is an optional process-local implementation of the
existing `save(TrainingResult, RunContext) -> ArtifactRef` provider contract. JSON,
representations and owned training-worker jobs omit this callback. AutoML invokes
it after a verified assessed pipeline exists, keeping storage imports out of
AutoML. Local composition can supply `gmldf.model_lifecycle.local.save`; full
workflow composition remains T020.

`TrainingResult.with_model_reference(reference)` validates the new model kind and
producing run and replaces only the current model role. For an evaluated result
it updates the assessed model reference too; for a refitted result it preserves
the evaluated model and report. Native prediction/pipeline bindings remain private
and attached. The provider owns publication integrity; this method does not grant
artifact trust. `assessment_fit_count` and `assessment_duration_seconds` record
the selected train-plus-validation refit separately from search-trial accounting.

`RunContext.trusted_artifact_roots` is an explicit allowlist of approved model
source roots, separate from the output artifact root. It defaults to empty and
survives JSON restoration as policy metadata. It does not imply pickle permission
or convert an integrity checksum into proof of trust. The local verified-byte
reader additionally requires its load capability and secure descriptor traversal.

Optional full-data refit records `TrainingResult.refit_fit_count` and
`refit_duration_seconds` separately from candidate/assessment accounting.
The returned `model` selects `refit_model` when requested; `assessment` and
`predictions` continue to describe the evaluated artifact and its untouched test
window. See [refit semantics](refit.md).

`RunResult.training` optionally carries the full core `TrainingResult`, including
its selected model and separate evaluated/refit identities. Associated immutable
model references must also appear in `artifacts`, and `trials` must equal the
training candidate evidence. Dataset handles and pipeline bytes remain private
and absent from JSON. Runs without training omit this field from serialized
output, preserving the data-only result shape.

Training preflight includes a mandatory `save` capability on the actual training
engine (the transfer target when explicitly enabled). Both capability permission
and operation policy must allow saving before any provider reads or fits data.
This prerequisite does not itself compose a training workflow.
