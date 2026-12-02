# Generic Machine Learning and Data Framework

`gmldf` is a configuration-driven Python library for batch data workflows and
bounded AutoML. Install the providers you need, describe the workflow in YAML,
and run it through Python or the command line in your own environment.

The same library coordinates ingestion, processing, explicitly configured model
candidates, hyperparameter search, evaluation, saved models, batch inference and
result publication. It is a generic framework: forecasting, classification,
regression and clustering are examples of its task capabilities, rather than a
single business use case built into the library.

**Current state:** version `0.1.0a1`, under development and not published to PyPI.
Local provider combinations have executed acceptance evidence. Cloud/database and
managed-platform implementations remain guarded as planned capabilities until
real service/host verification is available. See [support status](#hosts-and-support-status)
and [compatibility evidence](docs/compatibility.md) before choosing a deployment.

## Contents

- [Quick start](#quick-start)
- [What the framework does](#what-the-framework-does)
- [Components and execution flow](#components-and-execution-flow)
- [Installation and environments](#installation-and-environments)
- [Configuration guide](#configuration-guide)
- [Python and CLI usage](#python-and-cli-usage)
- [End-to-end examples](#end-to-end-examples)
- [Models, tuning and evaluation](#models-tuning-and-evaluation)
- [Results and saved models](#results-and-saved-models)
- [Hosts and support status](#hosts-and-support-status)
- [Errors and troubleshooting](#errors-and-troubleshooting)
- [Development and project layout](#development-and-project-layout)

## Quick start

Run these commands from the source checkout. Python 3.11+ is declared; the exact
native reference interpreter is CPython 3.11.18 on macOS ARM64.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[pandas]'

# Check YAML structure without reading data or importing a processing backend.
python -m gmldf validate --config examples/data-only/workflow.yaml

# Copy the synthetic recipe to a fresh directory and run the data workflow.
python examples/end-to-end/run.py --scenario data --output-dir runs/first-data
```

Expected `runs/first-data/data/runs/result.csv`:

```csv
record_id,amount
a,1.25
b,2.5
c,NULL
```

To run all seven local walkthroughs, install their selected extras:

```sh
python -m pip install -e '.[sklearn,arima,polars,duckdb]'
python examples/end-to-end/run.py --scenario all --output-dir runs/first-walkthrough
```

The ML walkthroughs train, evaluate, save an immutable model, configure its returned
URI, reload that model under an explicit trust policy, and write batch predictions.
The script prints a JSON summary and saves it to
`runs/first-walkthrough/summary.json`. Select a **new output directory** for each
invocation; existing workspaces are protected. See the complete
[walkthrough guide](examples/end-to-end/README.md).

## What the framework does

- Reads declared sources through connector providers and validates their schemas.
- Executes a named processing graph using the engine selected in config.
- Trains only algorithms listed by the user, with an explicit task and metric.
- Resolves versioned default search domains and applies configured overrides.
- Bounds training with explicit trial/time limits and records failed trials.
- Selects the best successful candidate according to the configured metric and
  evaluation protocol, rather than promising a universally best model.
- Returns an evaluated model by default; an optional full-data refit returns a
  distinct model while preserving the evaluated artifact and report.
- Loads approved saved pipelines for inference without fitting again.
- Publishes configured datasets and retains per-output commit evidence.

Users provide the host, dependencies, identity and any native session. The library
executes in that process/host. Containerization and user-managed platform jobs can
host it; the package itself does not provision infrastructure, submit remote jobs,
publish images, deploy serving endpoints or operate a cluster.

## Components and execution flow

```mermaid
flowchart TD
    A[Python API or CLI + YAML] --> B[Config validation]
    B --> C[Capability and policy preflight]
    C --> D[Data I/O: read and validate sources]
    D --> E[Configured processing graph]
    E --> F{Workflow kind}
    F -->|data| J[Result writers]
    F -->|train| G[Configured candidates and bounded tuning]
    G --> H[Evaluation and immutable model publication]
    H --> J
    F -->|infer| I[Trusted model load and prediction]
    I --> J
    J --> K[RunResult, receipts, events and artifacts]
```

| Component | Responsibility | Code and guide |
|---|---|---|
| Core | Typed config, schemas, public errors, capabilities, policy, redaction and run/result contracts | [`core`](src/gmldf/core), [configuration](docs/configuration.md) |
| Execution | Public `run`/`HostContext`, CLI, host binding, run identity, cancellation and resource ownership | [`execution`](src/gmldf/execution), [Python API](docs/python-api.md) |
| Workflow | Resolve named dependencies, coordinate stages, propagate failure and preserve partial evidence | [`workflow`](src/gmldf/workflow), [workflow semantics](docs/workflow.md) |
| Data I/O | Source readers, schema contracts, destination writers and commit receipts | [`data_io`](src/gmldf/data_io), [I/O guide](docs/data-io.md) |
| Processing | Native pandas, Polars, DuckDB and Spark operations, learned preprocessing and explicit supported transfers | [`processing`](src/gmldf/processing), [shared semantics](docs/processing-semantics.md) |
| AutoML | Candidate adapters, defaults, split protocols, search, selection, assessment and optional refit | [`automl`](src/gmldf/automl), [tuning](docs/tuning.md), [evaluation](docs/evaluation.md) |
| Model lifecycle | Immutable bundles, dependency/signature checks, trusted loading, prediction and optional MLflow integration | [`model_lifecycle`](src/gmldf/model_lifecycle), [model bundles](docs/model-bundles.md) |

A provider is an implementation for an exact supported combination, such as a
connector plus engine/profile or algorithm plus task/engine/profile. Installing a
package does not enable every combination. Unsupported requests fail explicitly;
there is no silent engine replacement or automatic addition of model candidates.

## Installation and environments

Install from the checkout or a locally built wheel; `pip install gmldf` from PyPI
is not currently a supported distribution route.

```sh
# Core configuration validation and public API only.
python -m pip install -e .

# Choose the dependencies required by your workflow.
python -m pip install -e '.[parquet,sklearn]'

# Alternatively, build and install the local wheel.
python -m pip install '.[dev]'
python -m build
python -m pip install 'dist/gmldf-0.1.0a1-py3-none-any.whl[sklearn]'
```

| Extra | Purpose / current boundary |
|---|---|
| `pandas` | Local pandas CSV processing |
| `parquet` | pandas and PyArrow local Parquet I/O |
| `polars`, `duckdb` | Independent native CSV/data processing profiles |
| `sklearn` | Classification, regression, clustering and fitted preprocessing |
| `arima` | Naive/ARIMA forecasting profile |
| `xgboost` | Native CPU classifier/regressor plus sklearn preprocessing |
| `prophet` | Native Prophet forecasting profile |
| `transfer` | Explicit bounded local Polars → pandas ML input transfer |
| `spark`, `spark_ml` | Separate pinned Spark processing / ML provider profiles |
| `delta` | Separate Spark/Delta data profile; requires caller-managed Java, session and jars |
| `mlflow` | Optional skinny tracking/registry client; server is supplied separately |
| `s3`, `adls`, `gcs`, `sqlserver`, `oracle`, `databricks`, `snowflake` | Candidate connector SDK profiles; native service/host verification is still required |
| `dev` | Tests, Ruff and package build tools |

Use separate environments when dependencies differ. In particular,
`spark`/`spark_ml` pin PySpark 4.3.0, while `delta` pins PySpark 4.2.0 and Delta
4.4.1. Installing all extras into one environment is not a supported strategy.

The [installation index](requirements/compatibility-index.json) and
[target-specific locks](requirements/locks) record 21 independently checked
runtime installations. Those locks target CPython 3.11.18/macOS ARM64; they are not
Linux/Windows or managed-runtime locks. Java, OpenMP, native ODBC and platform SDK
requirements are additional host concerns. See
[installation evidence and limitations](docs/evidence/install-profiles.md).

## Configuration guide

A workflow declares `schema_version: 1`, a name, workflow kind, processing engine,
execution profile, sources, steps and outputs. Training adds `ml`; inference adds
`model`. Training/inference also require an explicit `input_dataset` reference.

| Field | Meaning |
|---|---|
| `kind` | `data`, `train` or `infer` |
| `engine` | User-selected `pandas`, `polars`, `duckdb` or `spark` |
| `execution.profile` | Exact current-host capability profile, such as `local` |
| `connections` | Provider options and secret references; credentials are resolved separately |
| `sources` | Named inputs with connector, location/table/query and declared columns/options |
| `steps` | Named operations with explicit input references and parameters |
| `input_dataset` | Source/step used for ML; graph/list order never selects it implicitly |
| `outputs` | Dataset reference, connector, destination, mode and provider options |
| `ml` | Task, features/target, listed algorithms, preprocessing, split, metric and tuning budgets |
| `model.uri` | Saved model reference used by inference |

### A complete data workflow

This example reads CSV, selects two columns, casts an amount and sorts rows.
Save it beside an `input.csv` with `record_id,amount,category` columns and the
three synthetic records from [the existing input](examples/data-only/input.csv).

```yaml
schema_version: 1
name: typed-records
kind: data
engine: pandas
execution:
  profile: local
sources:
  - id: raw
    connector: csv
    location: input.csv
    columns:
      record_id: string
      amount: string
      category: string
    options:
      encoding: utf-8
      delimiter: ','
      null_values: ['NULL']
steps:
  - id: selected
    operation: select
    inputs: [raw]
    params:
      columns: [record_id, amount]
  - id: typed
    operation: cast
    inputs: [selected]
    params:
      columns: {amount: float64}
  - id: ordered
    operation: sort
    inputs: [typed]
    params:
      by: [record_id]
      ascending: true
      nulls: last
outputs:
  - id: result
    dataset: ordered
    connector: csv
    location: result.csv
    mode: error_if_exists
    options:
      encoding: utf-8
      delimiter: ','
      null_value: 'NULL'
```

Other shared operations include rename, filter, constant fill, joins and grouped
aggregates. Parameter, type, null, overflow and ordering support is provider-specific;
see [processing semantics](docs/processing-semantics.md). Learned imputation,
encoding and scaling belong to the model's fitted preprocessing pipeline.

### Training settings

The following is the `ml` section from the classification workflow; it is a
fragment, not a complete runnable config. The
[complete classification YAML](examples/classification/workflow.yaml) also declares
sources, outputs, `input_dataset`, feature roles and a stratified holdout.

```yaml
ml:
  task: classification
  features: [x, segment]
  target: label
  preprocessing:
    numeric: [x]
    categorical: [segment]
    scaler: standard
    unknown_categories: ignore
  algorithms:
    - name: sklearn.dummy_classifier
    - name: sklearn.logistic_regression
      search_space:
        C: [0.1, 1.0]
  evaluation:
    metric: accuracy
    greater_is_better: true
  tuning:
    max_trials: 3
    timeout_seconds: 60.0
    seed: 42
  split:
    method: stratified_holdout
    validation_fraction: 0.2
    test_fraction: 0.2
    seed: 42
  refit_on_all_data: false
```

Fixed `parameters` and finite `search_space` overrides modify versioned defaults.
Only listed algorithms participate; a baseline runs only when explicitly listed.
Task, metric, training engine and split must form a supported combination.

File paths in a YAML config resolve against that config's directory. Paths in a
mapping or validated spec resolve against `HostContext.base_dir` (the caller's
working directory by default). Output modes default to `error_if_exists`; append,
overwrite and upsert only work where the selected provider explicitly supports
them. Named sources/steps form an acyclic graph; references do not depend on their
position in the YAML list. Full field rules: [configuration](docs/configuration.md).

## Python and CLI usage

### Offline validation

```sh
python -m gmldf validate --config examples/classification/workflow.yaml
```

Validation checks config structure/references and reports
`capabilities_checked: false`. It does not read data, resolve secrets, authenticate,
fit models or certify backend compatibility. Execution performs separate capability
and policy preflight before business I/O where possible.

### Execute through the CLI

From a fresh checkout/example destination:

```sh
python -m gmldf run --config examples/data-only/workflow.yaml \
  --profile local --run-id data-demo --output-dir runs
```

This writes under `examples/data-only/runs`, because the config is located there.
Both the run ID and business destination must be fresh. Use the end-to-end runner
when you want a separate workspace rather than output beside the checked-in recipe.

### Execute through Python

```python
from pathlib import Path
from gmldf import HostContext, run

result = run(
    Path("examples/classification/workflow.yaml"),
    context=HostContext(run_id="classification-demo", output_dir=Path("runs")),
)
if result.status != "succeeded":
    raise RuntimeError(result.errors)

print(result.training.model.uri)
print(result.training.assessment)
```

`run` accepts a YAML path, a JSON-compatible mapping or a validated `WorkflowSpec`.
Preflight errors can raise canonical exceptions; execution failures return failed
results preserving known evidence. Optional host context fields bind a caller's
native session, credential resolver, deadline, cancellation callback or event sink.
The library preserves caller resource ownership. See [Python API](docs/python-api.md).

### Inference with a saved model

Put the returned `training.model.uri` into the inference config's `model.uri`, then
approve only its actual training-run directory. After the automated `all`
walkthrough above, make a new inference config with a fresh prediction destination:

```sh
python - <<'PYTHON'
from pathlib import Path
import yaml

folder = Path("runs/first-walkthrough/classification")
config = yaml.safe_load((folder / "inference.yaml").read_text())
config["outputs"][0]["location"] = "predictions-again.csv"
with (folder / "inference-again.yaml").open("x") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PYTHON
python -m gmldf run \
  --config runs/first-walkthrough/classification/inference-again.yaml \
  --run-id infer-again --output-dir runs \
  --trusted-artifact-root runs/train --allow-pickle
```

The new destination preserves the walkthrough's existing predictions. The trust
root above resolves relative to the copied inference config. Pickle permission is a
separate explicit approval for executable serialization; never grant it to models
from an untrusted source. JSON-native naive/Prophet models do not require pickle
permission. Inference reuses the saved preprocessing/model and never fits again.

## End-to-end examples

Run from the checkout with its installed library. Each command creates a fresh
workspace; config, synthetic inputs and outputs stay there.

| Scenario | Command after `python examples/end-to-end/run.py` | Install extra(s) | Result |
|---|---|---|---|
| pandas data pipeline | `--scenario data --output-dir runs/data-01` | `pandas` | Typed/sorted CSV and run evidence |
| Polars data pipeline | `--scenario data-polars --output-dir runs/polars-01` | `polars` | Native Polars processing and CSV |
| DuckDB data pipeline | `--scenario data-duckdb --output-dir runs/duckdb-01` | `duckdb` | Native DuckDB processing and CSV |
| Classification | `--scenario classification --output-dir runs/classification-01` | `sklearn` | Dummy/logistic selection, saved pipeline, predicted labels/probabilities |
| Regression | `--scenario regression --output-dir runs/regression-01` | `sklearn` | Dummy/Ridge selection, saved pipeline, numeric predictions |
| Clustering | `--scenario clustering --output-dir runs/clustering-01` | `sklearn` | KMeans selection, row-ID assignments, saved model and new-row clusters |
| Forecasting | `--scenario forecasting --output-dir runs/forecasting-01` | `arima` | Generated series, naive/ARIMA selection, evaluated model and 28-date forecasts |

See [end-to-end instructions](examples/end-to-end/README.md) for the stages,
output tree, summary interpretation and customization. The
[example catalog](examples/README.md) also covers Parquet, explicit Polars → pandas
transfer, enterprise policy and user-managed hosts. Spark/Delta and platform
examples have additional runtime/host prerequisites and are not included in `all`.

## Models, tuning and evaluation

| Task / backend | Configured algorithm IDs | Guide |
|---|---|---|
| Classification / sklearn | `sklearn.dummy_classifier`, `sklearn.logistic_regression` | [classification](docs/classification.md) |
| Regression / sklearn | `sklearn.dummy_regressor`, `sklearn.ridge` | [regression](docs/regression.md) |
| Clustering / sklearn | `sklearn.kmeans` | [clustering](docs/clustering.md) |
| Forecasting / pandas | `naive.last`, `statsmodels.arima`, `prophet` | [forecasting](docs/forecasting.md), [Prophet](docs/prophet.md) |
| Classification/regression / CPU XGBoost | `xgboost.classifier`, `xgboost.regressor` | [XGBoost](docs/xgboost.md) |
| Classification/regression / native Spark ML | `pyspark.logistic_regression`, `pyspark.linear_regression` | [Spark ML](docs/spark-ml.md) |

These are exact provider IDs, not a promise that every algorithm works on every
processing engine. For example, explicit supported Polars → pandas transfer can
feed local ML, while selecting DuckDB does not automatically convert its data.
Transfers require an enabled route plus row/byte bounds. No distributed-to-driver
collection is inferred from the presence of a pandas package.

For supervised/forecasting holdout protocols, validation selects parameters;
selected parameters are fitted on the declared evaluation population and tested
on untouched rows. Learned preprocessing fits only its training population.
Explicit group/time/CV protocols have their own contracts. Clustering's held-out
selection score describes the declared assessment cohort; it is not supervised
test accuracy, and its `test_score` remains null.

`ml.refit_on_all_data: true` requests a distinct final fit on all permitted input
rows. `training.model` then points to the refit artifact, while `evaluated_model`
and assessment retain their original meaning. Forecast inference inputs must
follow the chosen artifact's actual cutoff, so the examples include separate
future feature files for evaluated and refitted origins. See
[evaluation](docs/evaluation.md), [refit](docs/refit.md),
[tuning budgets](docs/tuning.md) and [training limits](docs/training-limits.md).

## Results and saved models

A successful call returns a typed `RunResult`. It is also persisted under the
resolved `<output_dir>/<run_id>/` with structured evidence:

| Evidence | Meaning |
|---|---|
| `identity.json` | Run/attempt identity, config digest, code and actual dependency/runtime versions |
| `result.json` | Final status, source versions, errors, independent write receipts, artifacts and training evidence |
| `events.jsonl` | Structured stage/run events |
| Model bundle referenced by `training.model.uri` | Immutable checksum-bound model, fitted preprocessing, feature signature, dependencies and evaluation/search evidence |
| Configured prediction/data destinations | Business outputs; located according to each output specification |

`training.candidates` records successful/failed/skipped trials and scores;
`training.pipeline.selected_trial_id` identifies the selected candidate.
`training.assessment` records metric, direction and applicable assessment scores.
The model URI refers to a bundle, not a running prediction endpoint.

`source_versions` maps accepted sources to provider-reported snapshot/version
strings, or null when unknown. Local CSV/Parquet do not currently expose a stable
snapshot identity. A config digest is not a data snapshot guarantee.

Outputs are independent commits, not one transaction across destinations. A failed
workflow can retain a committed output or saved model. Inspect receipts before
manual recovery; an uncertain acknowledgement must never trigger a blind retry.
Normal workflow invocation does not automatically resume a reserved run ID.
See [source and commit guarantees](docs/evidence/io-guarantees.md),
[model loading](docs/model-loading.md) and [workflow semantics](docs/workflow.md).

Optional [MLflow tracking](docs/mlflow-tracking.md) and
[immutable registry inference](docs/model-registry.md) require explicit config,
identity/trust and a separately supplied endpoint. Installing MLflow does not
start a server or publish/deploy a model automatically.

## Hosts and support status

### Processing, storage and platform boundaries

| Area | Current evidence / limit |
|---|---|
| pandas, Polars, DuckDB | Verified native local subsets; consult the exact operation/I/O/type combinations |
| Local CSV/Parquet | Verified pandas file workflows; Polars/DuckDB CSV have their own profiles |
| Local Spark processing/ML | Verified pinned provider contracts with caller-owned classic Spark sessions; no universal public CSV or Connect claim |
| Local Delta | Verified public data workflow in a separate Spark4.2/Delta4.4.1/Java profile; local POSIX paths and bounded supported write modes |
| Docker | Real Linux ARM64 installed-package CSV/data invocation passes; nonroot/read-only runtime and durable outputs verified |
| Kubernetes | Manifest/comparison example exists; actual cluster/PVC/caller-launched acceptance remains unverified |
| S3, ADLS, Google Cloud Storage | Connector SDK/code/tests exist; real account and denied-identity acceptance remain pending |
| SQL Server, Oracle | Connector implementations exist; real database/driver compatibility remains pending; local SQL Server profile lacks native `libodbc` |
| Databricks, Snowflake | Explicit external/native modes and host examples exist; real workspace/service-host evidence remains pending |
| AWS-hosted execution | Host examples and opaque artifact-copy code exist; real identity/host/S3 acceptance remains pending |

Candidate public capabilities remain unavailable in normal preflight until their
required evidence is verified. Do not use an SDK install or local fake as proof
of a cloud service's semantics. Other architectures/versions require their own
checks. [Compatibility](docs/compatibility.md) is the detailed evidence index.

### Container and platform examples

The [container guide](docs/container.md) shows the image build and local invocation.
Its [recorded acceptance evidence](docs/evidence/container-invocation.md) identifies
the actual tested image/platform. Image publication and deployment are user-owned.

For [Databricks](docs/connectors/databricks.md) and
[Snowflake](docs/connectors/snowflake.md), choose execution mode explicitly.
External mode connects to the service from the caller's host; native mode requires
the approved host/session identity. Native Snowflake here means its supported
service/container-host path, not arbitrary Snowpark or stored-procedure support.
See [environment examples](examples/environments) for host prerequisites.

Connector options and mode restrictions:
[S3](docs/connectors/s3.md), [ADLS](docs/connectors/adls.md),
[GCS](docs/connectors/gcs.md), [SQL Server](docs/connectors/sqlserver.md),
[Oracle](docs/connectors/oracle.md), [Databricks](docs/connectors/databricks.md),
[Snowflake](docs/connectors/snowflake.md), [Delta](docs/connectors/delta.md).
Use secret references and host-supplied identity; do not store credentials in YAML.

## Errors and troubleshooting

| Symptom / code | What to check |
|---|---|
| `CONFIG_INVALID` | Field names/types, explicit input references, split protocol and YAML quoting |
| `CAPABILITY_UNSUPPORTED` | Exact engine/task/profile/algorithm/connector combination and pinned versions; planned capabilities remain guarded |
| Missing dependency hint | Install its named extra in the same interpreter running the command; then run `python -m pip check` |
| `POLICY_DENIED` | Caller policy/capability allowlist and approved artifact roots |
| `AUTH_FAILED` | Explicit credential references, host identity and provider connection settings |
| `DATA_INVALID` | Declared types, null policy, labels/features, IDs and temporal lattice |
| `RESOURCE_LIMIT` | Trial/time/transfer limits and the selected provider's supported resource controls |
| `OUTPUT_INCOMPLETE` / unknown receipt | Inspect retained artifacts and commit evidence before recovery |
| Existing output/run/workspace | Select fresh paths/IDs or an explicitly supported write mode; the walkthrough never replaces an existing workspace |
| Untrusted model / executable serialization | Approve the exact artifact root; enable pickle only for a model you trust |
| Spark/XGBoost/native driver import failure | Check the provider's Java/OpenMP/ODBC requirements in addition to pip dependencies |

The CLI returns 0 for success, 2 for configuration/capability/policy rejection,
1 for ordinary execution/publication failure, and 130 for confirmed cancellation.
Structured results go to stdout; run events/errors go to stderr. The walkthrough
script is a separate example program and exits nonzero if a stage fails; inspect
its retained run directory rather than assuming a summary means partial success.

## Development and project layout

```text
src/gmldf/
  core/              config, contracts, policy and capabilities
  data_io/           connector readers and result writers
  processing/        engine adapters and preprocessing
  automl/            candidates, search, splits and evaluation
  model_lifecycle/   bundles, loading, prediction and MLflow
  workflow/          stage coordination
  execution/         public API, CLI and host context
examples/             synthetic recipes and host templates
  end-to-end/         fresh-workspace automated walkthroughs
tests/                unit, contract, end-to-end and explicit integration gates
requirements/         provider constraints and target-specific install locks
docs/                 guides, decisions and compatibility evidence
tasks/                agreed plan, acceptance criteria and remaining work
```

Development checks for the equipped local profile:

```sh
python -m pip install -e '.[dev,pandas,parquet,arima,sklearn,polars,duckdb,xgboost,prophet]'
python -m pytest tests/e2e/test_end_to_end_examples.py -q
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python -m build --no-isolation
```

The full native command, macOS OpenMP setting and explicitly gated Java/service
checks are documented in [development](docs/development.md). Missing required
runtimes are not counted as verified passes. Nothing is published automatically.

Project decisions and scope: [confirmed intent](docs/intent/generic-data-ml-library.md),
[capability map](CAPABILITY-MAP.md), [module specs](CAPABILITY-MAP.md),
[architecture decisions](docs/decisions), [plan](tasks/plan.md) and
[remaining acceptance criteria](tasks/todo.md).

The BizInsights Databricks framework provided selective architectural inspiration.
Its code, customer logic and mandatory layer conventions were not copied. Examples
use synthetic data; their metrics demonstrate execution, not production model quality.
