# Compatibility evidence

See the [independent pinned installation matrix](evidence/install-profiles.md) and
[source/commit guarantees](evidence/io-guarantees.md). Installation evidence does
not promote a planned service capability to verified.

## Current status

This table distinguishes profiles to test from verified behavior. Only an executed check can change a row to verified.

| Capability/profile | Status | Evidence |
|---|---|---|
| Docker Desktop29.9.2 / Linux ARM64 / CPython3.11.18 / local CSV data invocation | Verified container data path | T028: real nonroot/read-only/network-disabled invocation, exact durable outputs; [image/runtime identity](evidence/container-invocation.md); no Linux model-fit or Kubernetes claim |
| CPython 3.11.18 / macOS arm64 / base install and offline config validation | Verified | T003–T004: editable install, clean standard-pip wheel install, 86 passing tests, Ruff, sdist/wheel build |
| Local CSV read/write / pandas3.1.1 / CPython3.11.18 / macOS arm64 | Verified | T007/T009:32 read,13 write,9 atomic-publication cases; pinned extra, lazy imports, safe errors and commit receipts |
| Data-only provider coordination / pinned local pandas profile | Verified | T010:20 workflow contracts including real CSV graph, failure propagation, independent commits and import isolation |
| Local CLI invocation / pinned local pandas profile | Verified | T011:16 CLI/local cases, config-relative paths, exact persisted results, exclusive run reservations |
| Clean offline pip install / local CSV recipe | Verified | T012:4 e2e cases, newly built wheel, isolated runtime/dev environments, config-only path changes and offline build |
| Local Parquet / PyArrow26.0.1 / pinned pandas profile | Verified | T013:26 nativeParquet cases,4 format permutations, missing-extra rejection in a clean CSV-only pip install |
| pandas select/cast/sort / pinned local pandas profile | Verified | T008:23 real pandas contract tests, stable ordering, strict casts, native handles and untouched inputs |
| Native pandas/Polars/DuckDB row/relational processing and local CSV invocation | Verified | T034–T042; strict typed operations/joins/aggregates and independent optional installs; per-provider limits in processing docs |
| Native Spark row/relational processing / PySpark4.3.0, Py4J0.10.9.9, Temurin21.0.13.1+2, CPython3.11.18 macOS arm64 | Verified processing provider | T043/T044:41 real JVM checks, also in a Spark-only pip environment; no public Spark CSV or remote platform claim |
| Explicit bounded local Polars → pandas training transfer | Verified | T045:15 focused checks, independent pip profile, actual naive/ARIMA recipe; distributed/unlisted routes reject |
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
| Local sklearn classification / scikit-learn1.9.1 and pinned sklearn profile | Verified local profile | T046–T048: stratified protocol, fold-local preprocessing, explicit prior/logistic candidates, bounded search/assessment/refit, trusted loading and native/transfer Python/CLI recipes |
| Local sklearn regression / pinned sklearn profile | Verified local profile | T049/T050: explicit random holdouts, mean/Ridge, shared bounded supervised trials/assessment/refit, trusted loading and pandas/transfer recipes |
| Local KMeans clustering / pinned sklearn profile | Verified local profile | T051/T052: bounded named holdouts/metrics, identity-preserving assignments, default evaluated/separate refit artifacts and trusted no-fit prediction |
| Local CPU XGBoost3.2.0 / pinned xgboost profile / CPython3.11.18 macOS arm64 | Verified local profile | T053: classifier/regressor, configured bounded search/assessment/refit, trusted no-fit loading, Python/CLI and independent pip profile; compatible OpenMP runtime required; GPU/distributed and Linux runtime evidence unverified |
| Local Prophet1.5.0 / CmdStanPy1.3.2 / CPython3.11.18 macOS arm64 | Verified local profile | T054: native Stan and JSON, shared search/assessment/refit, UTC microsecond origin and no-fit public inference; independent profile checks recorded in backlog |
| Native Spark ML / pinned spark_ml profile / classic Spark4.3.0 local session | Verified provider-contract profile | T055: logistic/linear pipelines, stable-id holdouts, bounded configured search, immutable native bundles and trusted no-fit prediction; remote/Connect and public CSV host binding remain separate |
| Group/time/CV / pandas sklearn and CPU XGBoost | Verified | T056:30 protocol/training/lifecycle cases,2 Python/CLI paths;28 applicable cases in isolated sklearn profile; explicit timestamp gaps and untouched test cohorts |
| Cloud/database/catalog connectors | Planned | T060–T070; verified local Delta is documented separately below |
| MLflow3.18.0 tracking / skinny client + separate server / CPython3.11 macOS arm64 | Verified local profile | T057:7 real-server/workflow/outage/redaction/deadline checks; clean independent client/server dependency checks; full-server co-install dependency check now passes with the shared dateutil2.9.0.post0 profile |
| MLflow3.18.0 immutable model registry / pandas sklearn / CPython3.11 macOS arm64 | Verified local profile | T058:8 real registry checks, including Python/CLI and mid-run alias changes; strict trust, corruption and file-size guards |
| User-launched Kubernetes invocation | Example implemented; live evidence unavailable | T032; cluster/PVCs and caller-launched result evidence unavailable; local Docker data invocation is verified separately |
| Existing Databricks/Snowflake/AWS hosts | Planned | T073–T077 |

Unknown combinations are unsupported. The package must fail explicitly rather than infer another engine, add algorithms, or collect data without explicit bounds.

See [host-profile requirements](decisions/host-compatibility.md) and the [complete task inventory](../tasks/todo.md). First-release scope still requires every named capability in at least one actually verified supported combination.

Tested core dependency versions: Pydantic 2.14.3, pydantic-core 2.50.4, PyYAML 6.0.3. This evidence does not verify any processing engine, connector, model, external host, or public PyPI installation.

Tested local CSV optional profile: pandas3.1.1, NumPy2.4.6, python-dateutil2.9.0.post0, six1.17.0 and tzdata2026.6. These exact versions are pinned in the optional profiles and checked by provider declarations. The dateutil4 experimental pin was replaced because Botocore requires<3; both pandas and Botocore accept2.9.0.post0. Latest integrated native snapshot:1536 passed (through T059 plus dependency compatibility correction),1 external portability check deselected,26 upstream warnings. All15 real MLflow tracking/registry checks pass with the new profile, and the independent Boto3/pandas/Parquet install is dependency-clean. Earlier76 explicit integration checks (61 Spark,15 owned-worker checks) remain recorded in the backlog; remote cloud/host evidence remains pending.

Earlier experimental bundles recording dateutil4 or a different exact dependency map are not silently migrated. Their files remain untouched; use the matching older code/profile or regenerate them under the current profile. Native loaders retain strict dependency checks.

The optional `.[arima]` runtime profile is pinned in pyproject.toml and checked by the `pandas_arima` fit declaration, including statsmodels, SciPy and transitive runtime versions. This evidence covers local univariate candidates and trusted native loading, with owned search/assessment/refit workers; local training workflows are implemented, local trusted inference and the forecasting recipe are verified; remote execution remains pending.

## Candidate Snowflake/GCS dependency alignment (2026-11-27)

Snowflake connector5.2.0 requires protobuf>=6.32.1,<7. The planned GCS and
Snowflake profiles now share protobuf6.33.6; a clean GCS+Snowflake standard-pip
coinstall passes dependency checks and47 relevant SDK/contract/install cases.
The isolated Snowflake-only profile passes32 applicable cases. These checks
verify local package/API compatibility, not access to a live account or a
Snowflake execution host. The earlier protobuf7 GCS-only evidence is superseded
by this shared candidate profile.

## Local Delta data profile (2026-11-30)

PySpark4.2.0/Delta4.4.1/Py4J0.10.9.9 with Temurin21.0.13.1+2,
CPython3.11.18/macOS arm64 passes25 installed-wheel checks, including14 actual
JVM/table cases. Public data-only workflows cover all eight native processing
operations and persist Delta output/runtime identity. Native append/overwrite/merge
use bounded transaction fingerprints and real log reconciliation. This profile
is distinct from Spark4.3 processing/ML; no new Spark4.2 ML, cloud storage,
Databricks or Spark Connect profile is inferred. See [Delta](connectors/delta.md).

## Candidate caller-owned platform hosts (2026-11-30)

Databricks installation/session examples have5 local contracts and3 collected
real-host gates. Snowflake service-OAuth mode, bounded rotating-token resolution
and data/train host templates have31 connected local checks,46 isolated SDK/wheel
checks and5 collected host gates. None of those collected gates was executed on
a live platform. Both host profiles remain unverified, and their connector
capabilities remain planned. Local Delta support does not change that status.
