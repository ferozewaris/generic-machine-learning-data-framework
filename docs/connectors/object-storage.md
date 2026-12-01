# Shared object-store transfer contract

T059 defines storage-only primitives for S3, ADLS and Google Cloud Storage
providers. They are not standalone workflow providers and do not certify any
cloud SDK/service combination. Concrete providers must perform capability/policy
checks and pass their own real integration gate before declaring support.

Storage and format are separate: `connector` selects the store; explicit `format`
selects CSV or Parquet. Filename extensions do not select parsers. Declared schema
and `format_options` belong to the codec, not the storage client.

```yaml
connector: s3
format: csv
location: s3://isolated-bucket/input.csv
columns:
  value: int64
options:
  max_bytes: 10485760
  max_rows: 100000
  expected_version: optional-native-version
  timeout_seconds: 30.0
  format_options:
    encoding: utf-8
    delimiter: ','
    null_values: [NULL]
```

`max_bytes` and `max_rows` are mandatory positive bounds. Storage transfer enforces
raw byte limits before and during download/upload. The codec adapter must enforce
row bounds before returning a materialized dataset; raw byte helpers do not parse
rows or certify schemas. Encoded-byte bounds are not a process heap/RSS limit.

`ObjectInfo` preserves the location, byte length, native version and ETag when
available. The provider declares immutable-version and conditional-read support.
An explicit expected version/ETag must be supported and match. Reads otherwise
prefer an immutable version, then an ETag precondition. Without either, they
reject unless `allow_unversioned: true` explicitly accepts limited reproducibility.
The returned snapshot records `consistency: version|etag|unversioned` and SHA-256
of the actual bytes. A pinned identifier does not promise indefinite retention.
An ETag is opaque and is never assumed to be a content checksum.

`ObjectSnapshot.source_version` is a stable JSON string containing this identity,
format and consistency evidence. Adapters retain it in `DatasetRef.source_version`
and the remote URI in `source_uri`. Existing events deliberately fingerprint
opaque version strings rather than exposing native storage identifiers.

A download checks response identity against its selected snapshot, exact byte
length and an optional `expected_sha256`. It exclusively creates a private staging
file, closes owned response streams and removes partial staging on failure.
Existing staging files are never replaced or removed. Format decoding happens
only after a complete verified transfer; malformed/schema-invalid data cannot
be returned as a successful dataset.

Writes use these declared semantics:

- `error_if_exists` requires a genuine provider-side atomic create-if-absent.
  A HEAD-then-unconditional-PUT sequence is not an implementation of this mode.
- `overwrite` requires an explicit, supported ETag or version compare-and-set
  condition. Stale conditions fail; there is no fallback to unconditional replace.
- Object append/upsert are unsupported by the shared contract.
- Serialize/validate into private staging before publication. The store consumes
  a bounded regular-file stream and returns its acknowledged identity.
- A confirmed acknowledgement produces a committed receipt with native version
  or ETag when available. Known precommit failures are `not_committed`; ambiguous
  errors after an attempted request are `unknown`. Malformed provider evidence
  cannot confirm a commit. Confirmed postcommit failures retain their receipt.
- No automatic retries, exactly-once promise or cross-object transaction exists.
  A changed payload retried after an uncertain create cannot replace the accepted
  object; stale overwrite conditions similarly protect a newer version.

Credential references resolve only through explicit execution-time
`connect_store`; offline `read_options`/`write_options` validation does not create
a client, resolve secrets or touch a store. Workload identity remains a provider
choice when no explicit references are supplied. Factories receive private
`Secret` values; external exception text is not returned. Concrete adapters own
clients they create and close them; byte helpers close their own response streams
without shutting down caller-owned clients/sessions.

Context cancellation/deadlines are checked at cooperative transfer boundaries.
`ObjectCancelled` escapes only after owned stream/staging cleanup. Provider SDK
requests must use finite timeouts bounded by the supplied settings/host deadline;
these primitives do not forcibly interrupt an already-blocked SDK call. A caller
must not report cancellation while its work is still running. Hard deadline
support needs the provider/resource-control evidence, not this contract alone.

Backend obligations include mapping missing/denied/stale responses to safe typed
errors, enforcing the declared server-side conditions, returning actual response
identity (or a snapshot guaranteed by the SDK's immutable/conditional request),
and accurately reporting uncertain publication. Fakes verify these contracts;
they establish no AWS/Azure/GCP compatibility claim.

Verification: `tests/contract/data_io/test_object_store.py`. SDK adapters and live
profile evidence are separate tasks T060–T062.
