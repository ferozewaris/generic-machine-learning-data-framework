# ADLS Gen2 coding profile

Install `gmldf[adls]` for the pinned pandas CSV/Parquet SDK profile. Public
capabilities remain **planned**: native SDK/HTTP contracts and a clean installation
pass; no authorized live Azure storage or denied-identity evidence was supplied.
Workflow preflight rejects planned capabilities before identity resolution.

This adapter supports explicit HTTPS file addresses under
`https://ACCOUNT.dfs.core.windows.net/CONTAINER/KEY` or the corresponding
`blob.core.windows.net` address. The named connection requires
`options.account_name`; addresses must match it before credentials resolve.
Only Azure public-cloud endpoints are implemented. ABFS URI syntax, other Azure
cloud domains, directory operations and ADLS Gen1 are not advertised.

The implementation uses Azure's documented
[Blob API interoperability with hierarchical namespace accounts](https://learn.microsoft.com/en-us/azure/storage/blobs/data-lake-storage-multi-protocol-access).
The operator supplies an existing Gen2 account/container and directory permissions;
the library does not create infrastructure or claim namespace rename atomicity.
Set `format: csv` or `parquet`, explicit read column types, positive
`max_rows`/`max_bytes`, and codec options under `options.format_options`, as in the
[shared object contract](object-storage.md). Set finite `timeout_seconds` if the
default 30 seconds is unsuitable.

Use workload identity with empty `credential_refs`, or an `account_key` reference
resolved only by the host callback. Inline secrets, SAS query strings, custom
endpoints and interactive browser authentication are unsupported. Owned SDK
clients/identity clients close after access, with no changes to global SDK state.

Reads use ETag conditions on each fully consumed range of at most 64 KiB. Native
VersionId reads are unsupported in this Gen2 profile. ETag and content digest are
retained in source snapshot metadata. Default writes are single BlockBlob PUTs
with `If-None-Match: *`; overwrite requires `expected_etag` and `If-Match`.
The explicit BlockBlob type prevents append-blob behavior. Append/upsert are
unsupported. Publications are capped at 4 MiB to keep this profile on one PUT;
larger dataset publication requires a separately verified conditional multipart
implementation. The SDK's
[upload and match-condition contract](https://learn.microsoft.com/en-us/python/api/azure-storage-blob/azure.storage.blob.blobclient?view=azure-python)
is checked by tests against actual HTTP request headers. This is implementation
evidence, not live service certification.

SDK retries are disabled, socket/request timeouts are finite, and cooperative
cancellation applies between transfer operations. Those bounds do not guarantee
a hard wall deadline. Ambiguous write acknowledgements remain `unknown`; no blind
replay or cross-object transaction is promised.

Opt-in `tests/integration/data_io/test_adls.py` requires both
`GMLDF_TEST_ADLS_APPROVED=1` and an explicitly approved disposable existing
`GMLDF_TEST_ADLS_PREFIX=https://ACCOUNT.dfs.core.windows.net/CONTAINER/PREFIX`.
It uses the operator's workload identity, synthetic rows and a UUID object,
then conditionally deletes only that object. It never creates a container or
lists storage. Missing approval fails an explicit integration run. Do not execute
it against an account without authorization. Collect live round trips, actual
denied-identity behavior and environment identities before verifying T061.
