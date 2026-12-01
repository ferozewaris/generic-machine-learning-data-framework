# Trusted model loading and prediction

The local POSIX provider loads versioned naive JSON and statsmodels ARIMA pickle
bundles through `gmldf.model_lifecycle.local.load`. It returns a `Predictor` whose
`predict(DatasetRef)` method returns a core `PredictionResult`.

```python
from gmldf.model_lifecycle.local import load

predictor = load(model_reference, inference_context)
predicted = predictor.predict(future_dataset)
```

The caller supplies an immutable `ArtifactRef`, a `RunContext`, and a native
pandas dataset. Context must explicitly allow `local_model_bundle_load` and
`local_forecast_predict`, and name approved directories in
`trusted_artifact_roots`. ARIMA additionally requires `local_pickle_load`.
An empty trusted-root list denies every source; output `artifact_root` grants
no read trust. These permissions do not follow from checksum equality.

Approved roots must be controlled by writers the caller trusts. Root approval
is a policy choice, not independent producer authentication or a digital
signature. Executable serialization runs with the caller's OS permissions;
Python explains why [pickle requires trusted data](https://docs.python.org/3.11/library/pickle.html).

The reader checks physical containment beneath an approved root, then opens
every directory and file through pinned descriptors with no-follow flags. Path
or symlink swaps during opening cannot redirect reads outside that hierarchy.
Only regular files are read, through nonblocking descriptors with bounded reads.
The whole-file SHA-256 must match the supplied immutable reference.

Version 1 accepts exactly four stored, unencrypted archive entries, with bounded
entry sizes and central directory. It never extracts files and accepts neither
ZIP64 nor archive comments. Duplicate manifest keys, missing preprocessing,
inconsistent metrics/trial evidence, wrong checksums and mismatched external
version/run identities reject before native model loading.

The native profile supports explicit empty preprocessing (identity), one
nonnullable timestamp input, and timestamp/float prediction outputs. Stored
signatures, task, format and dependency metadata are checked before decoding.
Python, gmldf, Pydantic and its core, and all backend dependency versions must
match exactly. Earlier development bundles missing runtime versions reject.
There is no compatibility fallback or automatic conversion.

After decoding, native fit, parameters, cutoff and feature identity must match
the stored metadata. ARIMA additionally requires a converged native fit, matching
optimizer iteration limit and the full fitted timestamp grid. Equivalent
frequency aliases, non-daily grids and offset-timezone representations are tested.
Loading never fits or accesses training sources.

Prediction requires precisely the stored input column, order, dtype and
nullability metadata, a nonempty bound pandas frame and matching declared row
count when provided. Timestamps must be aware, nonnull and exactly the future
grid beginning after this artifact's fitted cutoff. Missing or extra columns,
past dates, gaps, reordered dates and implicit string/time conversion reject
before forecasting. Inference never fits, fills, sorts or fetches data.

`predictor.model`, `feature_signature` and `fit` describe the loaded artifact.
Prediction results retain that immutable model reference and the inference
source URI/version. An evaluated bundle's report identifies its evaluated
archive; a refit bundle retains the original evaluated reference/report and its
own distinct fit cutoff. Scores do not claim measured refit performance.

Lower-level `trust.read_artifact` returns verified bytes; `local.read_bundle`
decodes the archive; `serializers.load_native` returns a fitted adapter plus
restored TrainingResult metadata. Public loading and prediction do not import
AutoML search, selection, assessment or workers, as checked in fresh processes.

The threat model covers forged/swapped references, filenames, malformed archives,
resource exhaustion and executable serialization. Model bytes can expose learned
state or history, so user-owned storage permissions matter. Safe errors omit
bytes and internal exception text. This local profile adds no network fetching,
external services, deployment, signatures or retention deletion. Dependency
audits and external-host checks remain in the release backlog.

```sh
.venv/bin/python -m pytest tests/contract/model_lifecycle tests/unit/model_lifecycle -q
```

For a configured local bundle URI, resolve approved metadata once before loading:

```python
from gmldf.model_lifecycle.local import resolve, load

reference = resolve(bundle_uri, context)
# Record this immutable reference for the inference run.
predictor = load(reference, context)
```

Resolution uses the same explicit load permission, approved roots, descriptor-safe
bounded read and complete archive checks. It computes the external content hash
and obtains the bundle version/producing run from validated metadata; it executes
no native model bytes. Loading rereads against that pinned checksum, so replacing
the selected path after resolution fails. A trusted root or computed hash does
not grant executable-serialization permission: ARIMA still requires the separate
pickle capability. Workflow/CLI inference uses this same resolution and loading path.

Workflow inference calls `predictor.validate_features(dataset)` before strict
`predict`. This boundary checks bound pandas batch column names/types, row-count
metadata and required nonnull values, then returns a new `DatasetRef` whose column
metadata matches the stored signature. The native dataframe, input metadata and
source identity are unchanged. This permits a nonnull batch from a nullable CSV
or Parquet source schema without pretending the source guarantees future nonnull
values. Native timestamp types and the exact future grid remain checked by
`predict`; direct `predict` retains its strict signature contract. Neither step
fits preprocessing or a model.

Trusted local classification payloads use
`gmldf.sklearn.classifier.pickle.v1` and the pinned sklearn profile. Both an
approved artifact root and separate `allow_pickle` permission are required.
Before deserialization the loader checks exact dependency compatibility and
permission; afterward it validates the concrete classifier, parameters, fitted
row/feature/class signatures and recorded preprocessing. Loading and prediction
never call fit. Classification prediction returns `prediction` and
`probability_0`, `probability_1`, ... in the fitted classifier's sorted class order;
that order is retained inside the fitted pipeline. Unseen categories obey the
configured preprocessing policy. This uses the same immutable bundle/checksum
and local-file trust boundary as forecasting.
The JSON `training.pipeline.class_labels` list maps `probability_0`, etc. to their
actual labels; a loaded classifier also exposes this order through `.classes`.
The loader verifies that mapping against native fitted classes before prediction.

The local regression format `gmldf.sklearn.regressor.pickle.v1` uses the same
approved-root, separate pickle permission and exact sklearn dependency checks.
It validates the concrete mean/Ridge model, parameters, fitted rows, preprocessing
and feature signatures, and returns one finite float64 `prediction` column.
Public loading and inference never fit. Regression has no class/probability map.

KMeans uses `gmldf.sklearn.kmeans.pickle.v1`, the same explicit trust/pickle gates,
and exact sklearn dependencies. The loader verifies held-out assessment metadata,
fit counts, row/feature signatures, preprocessing, seed/parameters, centers and
stored labels. Prediction preserves the declared unique nonnull row ID and returns
`row_id_column` plus integer `cluster`. IDs are required inputs but never learned
features. Cluster labels remain stable for the same fitted artifact; a separate
full-data-refitted artifact may label clusters differently.
