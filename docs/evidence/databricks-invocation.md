# Databricks invocation evidence

Status: unverified; no existing workspace/catalog/runtime is available. Local
contracts verify explicit session forwarding and offline validity of data/train
templates. The real gate must pass after the native connector profile is verified.
No host was launched or mutated during local coding.

Adapt `examples/environments/databricks/data.yaml` and `train.yaml`: choose the
approved workspace, existing synthetic Delta input/version, and fresh result
catalog tables under an isolated prefix. Training selects only the configured
native linear regression candidates and bounded tuning/split settings. Input
fixtures need unique int64 id, float64 x/target and enough rows for the split.

Call `run_workflow(config_path, session=existing_session, run_id=unique_id,
output_dir=durable_mounted_path)` from run.py, or use gmldf.run with the same explicit
HostContext. Output metadata/models must live on an operator-provided durable
volume; the library does not mount it or upload images. The caller retains session
ownership. Spark4.2 local Delta support is a separate profile and does not establish
Databricks native support.

The opt-in gate takes the same `provided_databricks_session` pytest fixture as the
installation gate and these explicit settings:

- GMLDF_TEST_DATABRICKS_HOST_APPROVED=1
- GMLDF_TEST_DATABRICKS_HOST_DATA_CONFIG and ..._TRAIN_CONFIG
- GMLDF_TEST_DATABRICKS_HOST_OUTPUT_ROOT (existing durable volume)
- GMLDF_TEST_DATABRICKS_HOST_RESULT_TABLE_PREFIX (approved catalog.schema.prefix)

```sh
python -m pytest tests/integration/execution/test_databricks_invocation.py -m integration -q
```

The gate checks normal public data/training execution, committed table receipts,
model/trial evidence, exact persisted RunResult/runtime identity and continued use
of the supplied session. It creates only configured new result tables; no overwrite
or automatic catalog cleanup is performed. Operators own those explicitly scoped
results and their cleanup. Library/provider preflight rejects unverified or
incompatible combinations; the test never overrides capability status. No remote
submit/status/cancel, cluster or job-management client is involved.
