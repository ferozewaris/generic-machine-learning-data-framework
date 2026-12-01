# GCS coding profile

Install `gmldf[gcs]` for the pinned pandas CSV/Parquet SDK profile. Capabilities are
**planned** until approved live Google Cloud Storage checks and denied-identity
evidence pass. Local SDK HTTP contracts do not certify service compatibility.

Use explicit `gs://bucket/key` locations, `format: csv` or `parquet`, read column
types, and a named connection with `options.project` set to the intended GCP
project id. This profile uses Application Default Credentials/workload identity;
`credential_refs` must be empty. The library does not load a service-account key
from config or accept custom/emulator endpoints. Credentials are discovered only
at access time, not when selecting or validating a provider.

The operator must set
`DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA=true`. This pinned SDK otherwise
starts a background bucket-metadata fetch using its own timeout/retry policy,
even when the requested operation disables retries. The adapter rejects that
runtime before creating credentials/clients; it does not change the host's
process environment or SDK globals. Keep this setting stable during the run.
The behavior and opt-out are visible in the
[SDK source](https://github.com/googleapis/python-storage/blob/main/google/cloud/storage/_helpers.py)
and [SDK environment setting](https://github.com/googleapis/python-storage/blob/main/google/cloud/storage/_opentelemetry_tracing.py).

Reads retain the canonical generation and pin each fully consumed range of at
most 64 KiB to that generation. No transparent decompression changes the stored
bytes. Native generation reads are supported; explicit ETag pinning is not part
of this profile. The shared layer hashes the complete fetched bytes and checks
`expected_sha256` when supplied. Range responses do not carry a whole-object
checksum; see the [Google SDK contract](https://docs.cloud.google.com/python/docs/reference/storage/latest/google.cloud.storage.blob.Blob).

Default `error_if_exists` writes use `if_generation_match=0`. `overwrite` requires
an explicit positive canonical `expected_version` generation. Append/upsert and
unconditional overwrite are unsupported. Publications use CRC32C and a single
multipart HTTP request capped at 8 MiB; resumable uploads and their cleanup/retry
semantics are not implemented. SDK retries are disabled for operations. Unknown
acknowledgements retain uncertain receipts rather than being replayed.

As with the [shared object contract](object-storage.md), options require positive
`max_rows` and `max_bytes`, finite `timeout_seconds`, and codec framing under
`format_options`. Bounds are not a heap ceiling or hard wall deadline. Owned
clients/private staging are cleaned up after access.

`tests/integration/data_io/test_gcs.py` is opt-in: supply
`GMLDF_TEST_GCS_APPROVED=1`, an approved disposable existing
`GMLDF_TEST_GCS_PREFIX=gs://bucket/prefix`, the explicit
`GMLDF_TEST_GCS_PROJECT`, and the SDK metadata opt-out above. It creates synthetic
UUID objects and deletes only those exact generations, without listing storage
or creating a bucket. Missing approval fails an explicit run. No live test was
executed here; these settings do not authorize access to an account.
