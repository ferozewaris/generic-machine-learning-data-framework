# Generic Machine Learning and Data Framework

A planned pip-installable, configuration-driven Python library for data processing and AutoML. Users invoke it through Python or CLI in their own supported environment.

- Config-selected Spark, pandas, Polars, or DuckDB processing.
- Classification, regression, forecasting, and clustering.
- Only user-listed algorithms and an explicit selection metric; default overridable search ranges and bounded tuning.
- All requested ingestion connectors and file/table/database/Delta outputs, through optional compatible providers.
- Explicit size-limited cross-engine transfers and optional full-data refit with preserved evaluation evidence.
- Lightweight base installation plus optional backend dependencies. No infrastructure provisioning or remote-job management.

Implementation has started. Available now: an installable base package, offline configuration validation, shared metadata/preflight contracts, optional schema-checked [local CSV/Parquet reads and atomic writes](docs/data-io.md), [pandas select/cast/sort](docs/processing.md), [data/train/infer workflow coordination](docs/workflow.md), and [local CLI execution](docs/local-execution.md). Internal naive/ARIMA forecast search and untouched test assessment, owned training workers, and [local model-bundle saving](docs/model-bundles.md) and [trusted native loading/prediction](docs/model-loading.md) and [optional full-data refit](docs/refit.md) are also verified. Local naive/ARIMA training and trusted inference run through Python coordination and the CLI with immutable artifacts, strict feature checks and required output semantics. Other ML tasks, further processing operations, other connectors, and CLI cancellation remain in the backlog. No package has been published to PyPI.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m gmldf validate --config examples/validation/workflow.yaml
```

You can also install with pip inside an existing Python 3.11+ environment: `python -m pip install -e .`. uv is a development convenience only.

The validation command does not read configured data, resolve secrets, train models, or certify backend compatibility. Run the [local data quickstart](docs/quickstart.md) or the [forecasting train/infer recipe](docs/forecasting.md). See [configuration](docs/configuration.md), [development commands](docs/development.md), and [actual compatibility evidence](docs/compatibility.md).

Start with the [confirmed intent](docs/intent/generic-data-ml-library.md), [capability map](CAPABILITY-MAP.md), [implementation plan](tasks/plan.md), and [task backlog](tasks/todo.md).
The capability map links the eight module specs. All requested capabilities belong to the first release; implementation examples are not smaller releases.
