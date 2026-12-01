# Source provenance and commit recovery

## Public evidence

RunResult.source_versions maps each successfully accepted source ID to the exact
provider-reported version/snapshot string, or JSON null when no version is known.
It is omitted when no source was accepted, preserving legacy manifest shape.
A missing key means the source was not successfully accepted; null means it was
read without a known snapshot identity. Both limit reproducibility. This map
contains source metadata only, never DataFrame handles or business rows.

Provider strings are opaque and keep their documented semantics. URL credentials
and sensitive nested JSON diagnostics are redacted before public persistence;
redacted metadata cannot reconstruct a snapshot. A checksum-like string alone is
not a claim of atomic capture or immutable retention. The config digest identifies
which source configuration produced the evidence; retain that approved config.
Malformed provider snapshot objects fail the source before dependent outputs.
Tracking receives the same validated result metadata.

Current local CSV/Parquet readers do not expose a stable snapshot/version and
therefore record null. The library does not fabricate a file hash after reading
and call it a consistent source snapshot. Repeatability requires external input
immutability or a separately verified provider that pins a version.

## Current guarantee matrix

| Provider/profile | Source evidence | Writes/recovery | Status |
|---|---|---|---|
| Local CSV/Parquet and native local row engines | No stable file version; explicit null | Documented atomic local file publication; no automatic workflow resume | Verified subsets in compatibility.md |
| Local Spark4.2/Delta4.4.1 | Table UUID and required version | Create protection; bounded append/overwrite/keyed merge with native transaction IDs and payload/config fingerprints; explicit history reconciliation | Verified local POSIX profile only |
| S3 | Native version or ETag-pinned read | Create-only or conditional overwrite; no append/upsert or blind retry | Planned pending real account evidence |
| ADLS Blob interoperability | ETag-pinned ranged reads | Create-only or ETag-conditional single-blob overwrite | Planned pending real account evidence |
| GCS | Native generation-pinned reads | Create-only or generation-conditional overwrite | Planned pending real account evidence |
| SQL Server | Explicit limited read evidence | New-table write and operator-managed transactional ledger coded | Planned; no ODBC runtime/live DB proof |
| Oracle Thin | Explicit limited read evidence | Existing-table append and transactional operator ledger coded | Planned; no live DB proof |
| Databricks external/native | Requested Delta version/table UUID and mode; exclude concurrent table replacement | Native create-only commit marker/version; external write unsupported | Planned; no workspace/runtime proof |
| Snowflake external/service OAuth | Query UUID, statement scope, explicit identity mode; no repeatable snapshot claim | One create-only CTAS; unknown acknowledgement is not retry-safe | Planned; no account/service-host proof |
| Opaque S3 model-bundle copies | Explicit source checksum/version | One create-only PUT; no remote loading/serving or automatic retry | Planned pending real object/host proof |

SDK/request-shape tests and shared real SQLite transaction tests are useful coding
evidence; they do not certify cloud services or enterprise database drivers.
Unknown commits cannot become retry-safe merely because a timeout or cleanup
completed. Public preflight keeps unverified profiles unavailable.

## Explicit recovery

Normal workflow invocation never retries/resumes writes automatically. Reusing a
reserved run ID still rejects; a provider reconciliation does not rewrite the
original failed RunResult or turn a failed multi-output workflow into success.
All outputs/artifacts retain independent receipts; no cross-sink transaction is
claimed.

For the verified local Delta profile, an operator can explicitly invoke the same
approved provider write with the original run/output identity, config digest,
expected table UUID, stable data and write options. Matching retained transaction
history returns the original committed table/version. Changed payload/config/key
settings reject. Native transaction IDs prevent a second append after an
acknowledgement lost after a real commit. Missing required history fails with
uncertainty; no success is invented. Transaction retention/maintenance and
nondeterministic inputs have the limits documented in connectors/delta.md.

Acceptance commands for the existing supported local Delta environment:

```sh
python -m pytest tests/contract/data_io/test_provenance.py -q
python -m pytest tests/integration/data_io/test_commit_recovery.py -m integration -q
```

The recovery gate executes a public workflow, injects an exception after an actual
native append commit, verifies the persisted unknown receipt and pinned source
version, explicitly reconciles through the normal guarded provider, and rejects
changed-config replay without adding rows. The original failed manifest remains
unchanged. This is real commit plus injected lost acknowledgement evidence, not
process-kill or multi-machine durability evidence. External provider recovery
remains unverified; their public statuses do not inherit Delta's guarantees.
