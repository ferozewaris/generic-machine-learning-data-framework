# Example catalog

Start with the [automated end-to-end walkthroughs](end-to-end/README.md). They
create fresh workspaces, reuse the checked-in synthetic YAML/CSV recipes, and
complete data processing or training → saved model → trusted inference without
manual artifact-path replacement.

```sh
python -m pip install -e '.[sklearn,arima,polars,duckdb]'
python examples/end-to-end/run.py --scenario all --output-dir runs/example-tour
```

Run from the source checkout with the selected library extras installed. Each
invocation needs a new output directory. See the [main README](../README.md) for
architecture, installation, schema, Python/CLI usage and result interpretation.

## Local task and data recipes

| Directory | What it demonstrates | Guide / prerequisites |
|---|---|---|
| [data-only](data-only) | pandas CSV ingestion, select/cast/sort, typed CSV output | [quickstart](../docs/quickstart.md); `pandas` |
| [data-polars](data-polars) | Same configured data path using native Polars | `polars`; select `data-polars` in the walkthrough |
| [data-duckdb](data-duckdb) | Same configured data path using native DuckDB | `duckdb`; select `data-duckdb` in the walkthrough |
| [classification](classification) | Explicit dummy/logistic search, preprocessing, holdout and feature-only inference | [classification](../docs/classification.md); `sklearn` |
| [regression](regression) | Explicit dummy/Ridge search, preprocessing and numeric inference | [regression](../docs/regression.md); `sklearn` |
| [clustering](clustering) | KMeans selection, identity-preserving assignments and new-row clusters | [clustering](../docs/clustering.md); `sklearn` |
| [forecasting](forecasting) | Deterministic generator, naive/ARIMA selection, origin-aware inference, CSV/Parquet alternatives | [forecasting](../docs/forecasting.md); `arima`, plus `parquet` for Parquet |
| [forecasting/workflow-polars-transfer.yaml](forecasting/workflow-polars-transfer.yaml) | Explicit bounded Polars → pandas ML input transfer | [Python API transfer guide](../docs/python-api.md); `transfer,arima` |
| [enterprise](enterprise) | Caller policy, allowlists and required-output behavior | [enterprise guide](../docs/enterprise.md); local example profile |
| [validation](validation) | Offline configuration validation; deliberately nonexistent input | Base install; validation performs no business access |

For XGBoost/Prophet, use the explicit candidate substitutions and requirements in
[XGBoost](../docs/xgboost.md) / [Prophet](../docs/prophet.md), rather than assuming
they are included in `--scenario all`.

## User-managed environment examples

| Directory | Scope and actual status |
|---|---|
| [container](environments/container) | Real local Docker Linux ARM64 CSV/data invocation verified; see [container guide](../docs/container.md) |
| [kubernetes](environments/kubernetes) | User-launched manifest; needs existing cluster, volume, image and host evidence |
| [databricks](environments/databricks) | Explicit installation/host/session examples; real workspace verification pending |
| [snowflake](environments/snowflake) | Explicit supported service/container-host examples; real account/host verification pending |
| [aws](environments/aws) | Caller-host invocation and opaque model copy example; real host/identity/S3 evidence pending |

These are host recipes, not infrastructure deployment commands built into the
library. Installing a cloud SDK or running a local container does not certify a
managed platform or remote service. Local Spark/ML and Delta use distinct pinned
profiles and caller-owned sessions; see [Spark ML](../docs/spark-ml.md),
[Delta](../docs/connectors/delta.md) and [compatibility](../docs/compatibility.md).

## Use your own data

Copy a recipe to a new working directory. Set source locations/connections,
explicit columns/types/null handling, transformations, ML input, features/target,
splits, algorithms, metric, budgets and fresh outputs in its YAML. Keep credential
values out of files; supply referenced secrets through the approved host resolver.
Validate first, then execute with an appropriate supported profile.

File-relative paths resolve against the YAML directory. Direct train/infer
recipes need the returned model URI inserted into inference config and explicit
artifact trust; the automated walkthrough does that only for models it has just
created. Never approve an arbitrary external pickle as a convenience.
