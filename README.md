# Generic Machine Learning and Data Framework

A pip-installable, configuration-driven Python library for data processing and AutoML. Users invoke it through Python or CLI in their own supported environment.

- Config-selected Spark, pandas, Polars, or DuckDB processing.
- Classification, regression, forecasting, and clustering.
- Only user-listed algorithms and an explicit selection metric; default overridable search ranges and bounded tuning.
- All requested ingestion connectors and file/table/database/Delta outputs, through optional compatible providers.
- Explicit size-limited cross-engine transfers and optional full-data refit with preserved evaluation evidence.
- Lightweight base installation plus optional backend dependencies. No infrastructure provisioning or remote-job management.

Implementation is in progress. Verified local paths include CSV/Parquet workflows,
native pandas/Polars/DuckDB processing, Spark processing and ML on their pinned
profiles, and classification, regression, forecasting and clustering with
scikit-learn, XGBoost, naive/ARIMA and Prophet providers. Local Delta has its own
compatible Spark profile. Models use immutable bundles and trusted batch inference;
optional full-data refit preserves evaluation evidence.

Cloud/database connector and external-host code is present, with guarded examples.
Those public capabilities remain planned until real service/host evidence is
available. Local Docker CSV invocation is verified; Kubernetes host verification remains open. Nothing has been
published to PyPI. Check the [supported combinations](docs/compatibility.md),
[pinned installation profiles](docs/evidence/install-profiles.md), and
[remaining acceptance gates](tasks/todo.md).

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m gmldf validate --config examples/validation/workflow.yaml
```

You can also install with pip inside an existing Python 3.11+ environment: `python -m pip install -e .`. uv is a development convenience only.

The validation command does not read configured data, resolve secrets, train models, or certify backend compatibility. Run the [local data quickstart](docs/quickstart.md), the [forecasting train/infer recipe](docs/forecasting.md), or [classification](docs/classification.md). See [configuration](docs/configuration.md), [optional MLflow tracking](docs/mlflow-tracking.md), [immutable registry inference](docs/model-registry.md), [development commands](docs/development.md), and [actual compatibility evidence](docs/compatibility.md).

Start with the [confirmed intent](docs/intent/generic-data-ml-library.md), [capability map](CAPABILITY-MAP.md), [implementation plan](tasks/plan.md), and [task backlog](tasks/todo.md).
The capability map links the eight module specs. All requested capabilities belong to the first release; implementation examples are not smaller releases.


| Need | Documentation |
|---|---|
| Python invocation and config schema | [Python API](docs/python-api.md), [configuration](docs/configuration.md) |
| Algorithms, budgets and evaluation | [training](docs/training.md), [tuning](docs/tuning.md), [evaluation](docs/evaluation.md) |
| Model recipes | [forecasting](docs/forecasting.md), [classification](docs/classification.md), [regression](docs/regression.md), [clustering](docs/clustering.md), [XGBoost](docs/xgboost.md), [Prophet](docs/prophet.md), [Spark ML](docs/spark-ml.md) |
| Schema and processing semantics | [data I/O](docs/data-io.md), [processing](docs/processing.md), [shared semantics](docs/processing-semantics.md) |
| Failure and recovery meaning | [workflow](docs/workflow.md), [source versions and commit guarantees](docs/evidence/io-guarantees.md) |
| User-managed hosts | [container](docs/container.md), [environment examples](examples/environments), [host evidence](docs/evidence) |
| Connector options and limits | [connector guides](docs/connectors), [compatibility](docs/compatibility.md) |

The BizInsights Databricks framework provided selective architectural inspiration.
Its code, customer logic and mandatory layer conventions were not copied into this
library. Examples use synthetic data and illustrate interchangeable capabilities.
