# Compatibility evidence

## Current status

This table distinguishes profiles to test from verified behavior. Only an executed check can change a row to verified.

| Capability/profile | Status | Evidence |
|---|---|---|
| CPython 3.11.18 / macOS arm64 / base install and offline config validation | Verified | T003–T004: editable install, clean standard-pip wheel install, 86 passing tests, Ruff, sdist/wheel build |
| Local CSV read/write / pandas3.1.1 / CPython3.11.18 / macOS arm64 | Verified | T007/T009:32 read,13 write,9 atomic-publication cases; pinned extra, lazy imports, safe errors and commit receipts |
| Data-only provider coordination / pinned local pandas profile | Verified | T010:20 workflow contracts including real CSV graph, failure propagation, independent commits and import isolation |
| Local CLI invocation / pinned local pandas profile | Verified | T011:16 CLI/local cases, config-relative paths, exact persisted results, exclusive run reservations |
| Clean offline pip install / local CSV recipe | Verified | T012:4 e2e cases, newly built wheel, isolated runtime/dev environments, config-only path changes and offline build |
| Local Parquet / PyArrow26.0.1 / pinned pandas profile | Verified | T013:26 nativeParquet cases,4 format permutations, missing-extra rejection in a clean CSV-only pip install |
| pandas select/cast/sort / pinned local pandas profile | Verified | T008:23 real pandas contract tests, stable ordering, strict casts, native handles and untouched inputs |
| Further pandas/Spark/Polars/DuckDB processing | Planned | T034–T045 |
| Forecast data/temporal holdout validation / pinned local pandas profile | Verified | T014:27 tests;731 synthetic daily rows, exact675/28/28 windows, alternate frequency/columns |
| Explicit naive forecast candidate / pinned local pandas profile | Verified | T015:17 native-state and15 evaluation tests, causal MAE/fit accounting/JSON precision |
| Explicit ARIMA forecast candidate / statsmodels0.15.0 pinned profile | Verified | T016:45 native/evaluation contracts;675 training rows, origin forecasts, safe failures and causal MAE |
| Offline versioned candidate domains | Verified | T086:27 tests; explicit ids, valid overrides/fixed values, complete finite-grid validation and JSON evidence |
| Internal finite forecast search / pinned local profiles | Verified | T017:15 real-search and9 selection cases; only-listed trials, caps, failure provenance, validation ranking and real ties |
| Shared budgets and owned local process workers / CPython3.11.18 macOS arm64 | Verified | T018: budget/search-limit and actual-process tests; full-group stop, private IPC, native fitted-handle transfer and actual search/assessment/optional-refit budget reuse |
| Assessed naive/ARIMA pipeline preservation / pinned local profiles | Verified | T019:35 assessment/leakage cases; native snapshots/roundtrip predictions, published core result, separate accounting, drift rejection and late-stop artifact retention |
| Optional full-data naive/ARIMA refit / pinned local profiles | Verified | T085:17 real contracts +2 CSV/config provider e2e cases; selected-only fit, immutable evaluated/refit identities, original scores, separate accounting and original shared-budget enforcement |
| Trusted naive/ARIMA loading and prediction / local POSIX CPython3.11.18 macOS arm64 | Verified | T022:52 roundtrip/12 trust cases plus bounded decoder contracts; strict signatures/dependencies, source+pickle policy, original predictions, no hidden fitting or orchestration imports |
| Local model-bundle save / CPython3.11.18 macOS arm64 | Verified core provider contract | T021:18 cases; atomic checksum-bound immutable archives, no AutoML/backend imports. Trusted public loading is verified separately below |
| Local naive/ARIMA training workflow and CLI / pinned local profiles | Verified | T020: real CSV pipelines and CLI with evaluated/refit identities, safe failures, required outputs and exact selected dependency metadata |
| Local trusted inference workflow/CLI and forecasting CSV/Parquet recipe | Verified | T023/T024: actual artifact origins, no fitting, explicit trust/pickle permission, immutable resolution and required-output semantics; four format/refit recipe cases with independent MAE and1e-6 parity |
| Workflow failure/receipt/retry contracts / pinned local profiles | Verified | T025: confirmed vs uncertain model publication, direct/workflow evidence, failed-attempt reservation, strict append preflight, dependency matrix and confirmed preflight cancellation |
| Other requested ML task/backend integrations | Planned | T046–T056 |
| Cloud/database/catalog connectors and Delta outputs | Planned | T059–T072 |
| MLflow lifecycle | Planned | T057–T058 |
| User-launched container/Kubernetes invocation | Planned | T028, T032 |
| Existing Databricks/Snowflake/AWS hosts | Planned | T073–T077 |

Unknown combinations are unsupported. The package must fail explicitly rather than infer another engine, add algorithms, or collect data without explicit bounds.

See [host-profile requirements](decisions/host-compatibility.md) and the [complete task inventory](../tasks/todo.md). First-release scope still requires every named capability in at least one actually verified supported combination.

Tested core dependency versions: Pydantic 2.14.3, pydantic-core 2.50.4, PyYAML 6.0.3. This evidence does not verify any processing engine, connector, model, external host, or public PyPI installation.

Tested local CSV optional profile: pandas3.1.1, NumPy2.4.6, python-dateutil4.0.0, tzdata2026.6. These exact versions are pinned in `.[pandas]` and checked by its local reader declaration. Total current suite:914 tests. Local data coordination, CLI and clean-install CSV recipe are verified; Parquet is additionally verified with PyArrow26.0.1; cancellation/recovery and remote hosts remain pending.

The optional `.[arima]` runtime profile is pinned in pyproject.toml and checked by the `pandas_arima` fit declaration, including statsmodels, SciPy and transitive runtime versions. This evidence covers local univariate candidates and trusted native loading, with owned search/assessment/refit workers; local training workflows are implemented, local trusted inference and the forecasting recipe are verified; remote execution remains pending.
