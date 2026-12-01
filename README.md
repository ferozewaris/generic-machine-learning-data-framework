# Generic Machine Learning and Data Framework

A planned pip-installable, configuration-driven Python library for data processing and AutoML. Users invoke it through Python or CLI in their own supported environment.

- Config-selected Spark, pandas, Polars, or DuckDB processing.
- Classification, regression, forecasting, and clustering.
- Only user-listed algorithms and an explicit selection metric; default overridable search ranges and bounded tuning.
- All requested ingestion connectors and file/table/database/Delta outputs, through optional compatible providers.
- Explicit size-limited cross-engine transfers and optional full-data refit with preserved evaluation evidence.
- Lightweight base installation plus optional backend dependencies. No infrastructure provisioning or remote-job management.

Implementation is in progress. Verified local paths include schema-checked CSV/Parquet data workflows, native pandas/Polars/DuckDB processing, the public Python/CLI API, bounded explicit Polars → pandas training transfer, naive/ARIMA forecasting and scikit-learn [classification](docs/classification.md), [regression](docs/regression.md) and [clustering](docs/clustering.md). Models have immutable bundles, trusted no-fit inference, explicit cancellation/time limits and separate optional full-data refit. Native Spark row/relational processing is verified separately on a pinned local Java profile. Containers/Kubernetes examples are present but live host checks, further model families, cloud/database connectors and platform profiles remain incomplete. Nothing has been published to PyPI. See [compatibility evidence](docs/compatibility.md) and the [remaining tasks](tasks/todo.md).

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m gmldf validate --config examples/validation/workflow.yaml
```

You can also install with pip inside an existing Python 3.11+ environment: `python -m pip install -e .`. uv is a development convenience only.

The validation command does not read configured data, resolve secrets, train models, or certify backend compatibility. Run the [local data quickstart](docs/quickstart.md), the [forecasting train/infer recipe](docs/forecasting.md), or [classification](docs/classification.md). See [configuration](docs/configuration.md), [optional MLflow tracking](docs/mlflow-tracking.md), [immutable registry inference](docs/model-registry.md), [development commands](docs/development.md), and [actual compatibility evidence](docs/compatibility.md).

Start with the [confirmed intent](docs/intent/generic-data-ml-library.md), [capability map](CAPABILITY-MAP.md), [implementation plan](tasks/plan.md), and [task backlog](tasks/todo.md).
The capability map links the eight module specs. All requested capabilities belong to the first release; implementation examples are not smaller releases.
