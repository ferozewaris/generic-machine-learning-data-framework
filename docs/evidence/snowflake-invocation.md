# Snowflake service-host evidence

Status: candidate/unverified. No existing Snowflake host/account is available.
Local SDK/contract checks do not establish that anything ran inside Snowflake.
T075/T076 remain incomplete until actual host execution and boundary gates pass.

The first candidate host is an existing caller-managed Snowpark Container Services
container with compatible CPython/pandas/sklearn/native system libraries and a
persistent mounted output volume. It runs the ordinary library in that process.
The SQL connector may query a warehouse; processing/training execute in the
container using the engine named in config. This does not introduce a Snowpark
engine, implicit to_pandas extraction, stored-procedure deployment or a promise
that all engines run in a warehouse.

Operators install the built wheel with `gmldf[snowflake]` (and `sklearn` for the
training template) using their existing approved image/environment procedure.
No compute pool, image repository, service, network integration, job or image is
created by the library or tests. Dependency pins cover the local candidate SDK;
Linux/container compatibility still needs real installation evidence.

Adapt examples/environments/snowflake/data.yaml and train.yaml to explicit
SNOWFLAKE_ACCOUNT/SNOWFLAKE_HOST values, approved warehouse/role, existing synthetic
input and fresh destination tables in an approved schema/prefix. The native mode
binds to those platform variables before reading a token. The example resolver
reads only `snowflake_service_token` from the operator-approved mounted rotating
token path, at access time, bounded to64KiB. The token is never saved in config,
metadata or evidence. Native and external modes remain distinct; no fallback.

Call `run_workflow(config_path, run_id=unique_id, output_dir=durable_mount)` from
examples/environments/snowflake/run.py inside the host. The data fixture needs
int64 ID, REAL x, TEXT segment/label, with enough rows/classes for the declared
stratified split. The caller supplies existing access; the templates create only
configured new result tables. Operators retain and clean up those exact results.

The opt-in gates require these explicit settings in the actual service container:

- GMLDF_TEST_SNOWFLAKE_HOST_APPROVED=1 and ..._HOST_ID (operator-recorded host ID)
- ..._DATA_CONFIG and ..._TRAIN_CONFIG (adapted approved configurations)
- ..._OUTPUT_ROOT (persistent mounted path) and ..._RESULT_TABLE_PREFIX
- Optional ..._TOKEN_PATH when the platform uses a different approved token mount
- Platform-provided SNOWFLAKE_ACCOUNT and SNOWFLAKE_HOST

```sh
python -m pytest tests/integration/execution/test_snowflake_invocation.py -m integration -q
python -m pytest tests/integration/execution/test_snowflake_capabilities.py -m integration -q
```

Complete real connector evidence before promoting its planned capability status;
these tests do not bypass preflight. The public gate checks data and training,
committed receipts, models/trials, persisted RunResult/dependencies and writes
host-evidence.json beside it. The host ID/environment are operator-supplied
provenance, not cryptographic attestation. Keep actual platform installation/run
records with this evidence. Unsupported Spark/Polars/DuckDB Snowflake connector
pairs reject before credential resolution; engine changes never cause a transfer.

Source: [Snowflake service SQL identity](https://docs.snowflake.com/en/developer-guide/snowpark-container-services/spcs-execute-sql).
