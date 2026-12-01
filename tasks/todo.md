# Task List: Generic Data and Machine Learning Library

Status: Revised to the user-confirmed intent on 2026-11-05. Implementation has started; completed tasks include evidence below.
Intent: [confirmed intent](../docs/intent/generic-data-ml-library.md). Plan: [plan.md](plan.md).

## First-release completion rule

All originally requested connectors, four processing engines, four task families, requested ML integrations, outputs, and compatible host invocation belong to the first release.
Examples and intermediate milestones do not reduce that scope. A verified supported combination is required for each named capability; the full Cartesian product is not promised.
The library runs through Python/CLI in the user's host. It does not provision infrastructure or manage remote jobs.

## How to use this backlog

- 87 stable task ids: 86 required tasks plus optional T080 for a user's business dataset. Task checkmarks reflect recorded decision artifacts or executed acceptance checks; each completed task includes evidence.
- Original ids T001–T084 are retained. Host-control tasks were re-scoped to library installation/context/invocation. T085–T087 explicitly cover optional full-data refit, default tuning domains, and required config intent.
- Tasks are displayed in dependency order. Newly added ids may precede older consumers; numeric id alone is not the execution order.
- Each task has at most three acceptance criteria and five likely files; split a task before implementation if real scope exceeds that or one focused session.
- Commands/files are prospective. Tests establish behavior only after implementation; unavailable live environments remain unresolved evidence, never a mocked or skipped pass.
- Optional T080 can remain unchecked without blocking the generic release. All other required capabilities and their evidence must complete.
- Checkpoints follow each three displayed tasks. Review required work and keep the optional business-data task separate; do not hold unrelated work for a missing optional dataset.
- Existing host/credential/resource authorization governs live checks. Documentation does not authorize package publishing, remote launches, infrastructure changes, or paid/destructive activity.

## Stage 01: T001, T002, T003

<a id="t001"></a>

### [x] T001: Record remaining implementation defaults

**Description:** Carry the confirmed product decisions into engineering defaults without reopening release scope.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Reference the confirmed intent and record package name, Python range, schema library, and input limits as implementation decisions.
- [x] Document that every named connector/engine/task is first-release scope; fixtures, metrics, horizons, and budgets are configurable examples, not product defaults.
- [x] Keep unresolved dependency/host details explicit without blocking independent tasks or silently approving untested support.

**Verification:**

```sh
git diff --check
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Product intent is confirmed. Only unresolved technical choices need resolution before their implementation; routine choices can be proposed with rationale.

**Dependencies:** None

**Files likely touched:**

- `docs/decisions/library-contract.md`
- `SPEC-core-contracts.md`
- `docs/configuration.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-05):** Recorded package/Python/schema/limit choices in docs/decisions/library-contract.md; first-release scope unchanged.


<a id="t002"></a>

### [x] T002: Bound installation and host compatibility

**Description:** Define tested invocation profiles for the user's hosts without selecting an orchestration service.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] Define Python/dependency/CPU/driver/session profiles to test locally, inside containers/Kubernetes, AWS-hosted environments, Databricks, and Snowflake.
- [x] Separate platform connectors from execution inside a platform, declaring actual compatible engine/task pairs and unsupported modes.
- [x] Record existing identity/network/storage and test prerequisites; no EKS/ECS/Batch/SageMaker choice or remote-job API is required.

**Verification:**

```sh
git diff --check
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment-specific verification requires actual available authorized hosts; no provisioning is included.

**Dependencies:** T001

**Files likely touched:**

- `docs/decisions/host-compatibility.md`
- `docs/compatibility.md`
- `SPEC-execution.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-05):** Recorded all required host profiles and prerequisites in docs/decisions/host-compatibility.md; external live evidence remains planned.


<a id="t003"></a>

### [x] T003: Create an installable minimal package

**Description:** Select and pin the minimal development/core dependencies; do not install all optional backends.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Editable base install and wheel build work with the confirmed Python target.
- [x] Base import requires no pandas, Spark, MLflow, or cloud SDK; optional extras are documented.
- [x] pytest/Ruff/build tooling and pytest integration markers are configured without adding CI or a service.

**Verification:**

```sh
python3 -m pytest tests/unit/test_install.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T001

**Files likely touched:**

- `pyproject.toml`
- `src/gmldf/__init__.py`
- `tests/unit/test_install.py`
- `.gitignore`
- `docs/development.md`

**Estimated scope:** Medium (5 files).

**Evidence (2026-11-05):** RED: installation test failed before the package existed. GREEN: isolated editable install, pytest, Ruff, and source/wheel build passed on CPython 3.11.18 macOS arm64. Tested core: Pydantic 2.14.3 and PyYAML 6.0.3; dev: pytest 9.2.0, Ruff 0.17.3, build 1.6.1, Hatchling 1.33.0.


### Checkpoint C01: After T001, T002, T003

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 02: T004, T005, T006

<a id="t004"></a>

### [x] T004: Validate configuration through the CLI

**Description:** Deliver this core-contracts capability through the provider contracts, keeping previously completed paths working.

Implementation slices (same task id, independent red–green checks): T004a strict models and shape tests; T004b bounded YAML/reference validation; T004c CLI/report contract and documentation. Each slice changes at most five implementation files; task evidence is tracked here separately.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] The validate CLI accepts version-1 data/train/infer configs with explicit engine and kind-specific fields; reject bad versions, unknown/duplicate keys, unsafe YAML, and oversized input.
- [x] Duplicate ids, unresolved inputs/outputs, and cycles are rejected within configured input-size limits.
- [x] Validation performs no connector calls or credential resolution; only an explicitly requested report is written.

**Verification:**

```sh
python3 -m pytest tests/unit/core/test_config.py tests/contract/core/test_validate_cli.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T003

**Files likely touched:**

- `src/gmldf/core/config.py`
- `src/gmldf/__main__.py`
- `tests/unit/core/test_config.py`
- `tests/contract/core/test_validate_cli.py`
- `docs/configuration.md`

**Estimated scope:** Medium (5 files).

**Evidence (2026-11-05):** T004a/b/c completed with tests written RED before behavior. Strict model, safe YAML/reference, offline CLI/report, and near-limit profile-override regression tests pass. Full suite: 71 tests. Ruff/build passed; editable installation and standard-pip wheel installation in a clean base-only environment succeeded. Reports explicitly leave backend capabilities unchecked.

**Review follow-up:** Fixed scalar-constructor exception normalization and raw YAML parser traceback exposure. Fifteen regressions failed before the fix and pass afterward, covering Python tracebacks/logging and CLI exit/error output; full suite now passes 86 tests.


<a id="t005"></a>

### [x] T005: Define serializable run and artifact contracts

**Description:** Deliver this core-contracts capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] DatasetRef, ArtifactRef, RunContext, TrainingResult, PredictionResult, and write/run receipts have explicit fields and stable JSON forms.
- [x] Opaque dataframe/model handles stay out of serialized manifests; preserve metric direction, resolved search/default versions, evaluated/refitted/returned model references, and fit-data cutoffs.
- [x] Errors carry safe codes/field paths, chained internal causes, and retry safety; terminal states include UTC timestamps.

**Verification:**

```sh
python3 -m pytest tests/contract/core/test_types.py tests/unit/core/test_errors.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T004

**Files likely touched:**

- `src/gmldf/core/types.py`
- `src/gmldf/core/errors.py`
- `tests/contract/core/test_types.py`
- `tests/unit/core/test_errors.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-05):** T005a safe errors; T005b metadata/evaluated-refit contracts; T005c context/run/write receipts. New contracts failed before implementation. Strict-version/URI and output-commit/event regressions reproduced and fixed. 47 new tests (133 total) pass, as do Ruff/format/build. Message, assessment-attribution and retry-uncertainty mutations were caught; restored source rechecked. Independent five-axis review found no remaining actionable issues. Simplification removed only a redundant refit comparison, separately verified. See docs/contracts.md. No backend execution/support is implied.

<a id="t006"></a>

### [x] T006: Reject unsupported or denied work before access

**Description:** Deliver this core-contracts capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Unknown/unsupported combinations and denied source/operation/output/runtime policies fail before any provider access.
- [x] Lazy credential references resolve only at access time; secrets in URLs, context, and exception chains are absent from public output.
- [x] Capability statuses distinguish planned, verified, and unsupported; missing optional dependencies give actionable errors.

**Verification:**

```sh
python3 -m pytest tests/unit/core/test_preflight.py tests/unit/core/test_secrets.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T005

**Files likely touched:**

- `src/gmldf/core/capabilities.py`
- `src/gmldf/core/policy.py`
- `src/gmldf/core/secrets.py`
- `tests/unit/core/test_preflight.py`
- `tests/unit/core/test_secrets.py`

**Estimated scope:** Medium (5 files).

**Evidence (2026-11-05):** T006a lazy credentials/public diagnostics; T006b controlled dependency remedies; T006c exact capability and policy preflight. 33 added tests (166 total) pass. Missing modules/APIs and review regressions failed RED before fixes. Review fixed URI leakage/aggregate bounds, full operation policy coverage, format/transfer routes and prediction output provenance. Re-review has no actionable findings. Redaction/status mutations caught; source restored and checks rerun. Ruff/format/build pass. Registry fakes establish semantics only; no backend/platform support is claimed from them.

### Checkpoint C02: After T004, T005, T006

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 03: T087, T007, T008

<a id="t087"></a>

### [x] T087: Require explicit ML intent in config

**Description:** Make the confirmed explicit engine/task/algorithms/metric rules and safe refit/transfer defaults observable before model execution.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Missing engine/task/metric, empty/duplicate candidate lists, and invalid candidate/task/metric declarations produce exact field-path errors.
- [x] Unspecified refit and cross-engine transfer flags are false; enabled transfers require supported source/target and positive row/byte limits.
- [x] Registry tests prove no task/engine inference, installed-algorithm scan, unlisted-baseline insertion, or silent algorithm-variant substitution.

**Verification:**

```sh
python3 -m pytest tests/contract/core/test_explicit_ml_config.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T004, T006

**Files likely touched:**

- `src/gmldf/core/config.py`
- `tests/contract/core/test_explicit_ml_config.py`
- `docs/configuration.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-05):** T087a strict duplicate/task-metric/direction checks and disabled transfer object; T087b exact provider rejection paths and registry proofs. New failures reproduced RED before fixes;26 explicit-intent tests/192 total pass. Invalid candidate/task/engine combinations fail at candidate names; enabled transfers require bounds, matching processing source and an exact supported route. Only requested candidates are looked up; unlisted baseline dependencies remain untouched. Independent review has no actionable findings; mutation checks caught duplicate guard and path regressions. Ruff/format/build pass; no further simplification justified. No model/provider execution claimed.

<a id="t007"></a>

### [x] T007: Read a schema-checked local CSV

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] CSV reads honor declared encoding, delimiter, nulls, column types, and date parsing.
- [x] Malformed rows, schema mismatch, and missing files produce safe distinct errors; fixtures cover empty/Unicode/decimal/date values.
- [x] Read results expose engine/schema/source identity without hidden conversion; pandas is an optional backend dependency.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_csv_read.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T006

**Files likely touched:**

- `src/gmldf/data_io/base.py`
- `src/gmldf/data_io/csv.py`
- `tests/contract/data_io/test_csv_read.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-05):** T007a private dataset handle; T007b real pandas strict CSV reader; T007c usage/profile documentation.30 CSV contract tests plus core contracts give223 total passing tests. Encoding/delimiter/nulls/types/date/timestamp/decimal/empty/Unicode and safe distinct failure cases are covered; denied access opens no source. RED preceded implementation and all review fixes; row-width mutation caught. Independent re-review has no actionable findings. Separate simplification removed redundant UnicodeError catch;30 unchanged tests, Ruff/format/build pass. Pinned optional extra installed successfully; reader import remains backend-lazy. Source snapshot/version intentionally unknown. Documented YAML validated after quoting its literal NULL token.

<a id="t008"></a>

### [x] T008: Apply the example's stateless pandas steps

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Select, cast, and sort operate on named inputs with explicit null/type/time/ordering behavior.
- [x] Unknown operation names and incompatible engine handles fail without eval, arbitrary imports, or collection.
- [x] Expected-value fixtures cover empty data, invalid casts, ordering, and temporal types.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_pandas_basic.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T007

**Files likely touched:**

- `src/gmldf/processing/base.py`
- `src/gmldf/processing/pandas.py`
- `tests/contract/processing/test_pandas_basic.py`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-05):** Real pandas select/cast/sort implements the existing transform provider signature.23 focused tests/248 total pass, including named chaining, empty frames, copied inputs, stable multikey/null order, strict numeric/temporal behavior, unsupported handles/operations and authorization of all steps before processing. Missing module reproduced RED; finite-guard mutation caught5 failures. Independent review has no actionable findings; no simplification justified. Ruff/format/build and documented YAML checks pass. Other operations/engines remain incomplete; this is not a release milestone.

### Checkpoint C03: After T087, T007, T008

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 04: T009, T010, T011

<a id="t009"></a>

### [x] T009: Publish local CSV results safely

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] Default error_if_exists preserves an existing destination; explicit overwrite affects only that destination.
- [x] Atomic local publish is tested under injected failure and returns a truthful commit/retry receipt.
- [x] Append/upsert are rejected until their semantics are supported; ambiguous commits are never blindly retried.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_csv_write.py tests/unit/data_io/test_local_publish.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T007

**Files likely touched:**

- `src/gmldf/data_io/csv.py`
- `src/gmldf/data_io/local_publish.py`
- `tests/contract/data_io/test_csv_write.py`
- `tests/unit/data_io/test_local_publish.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-05):** T009a atomic local publisher; T009b typed pandas CSV writer; T009c usage/evidence.13 CSVwriter and9 publisher cases pass (270 total), covering existing/concurrent destination preservation, explicit overwrite, serialization/precommit/ambiguous/postcommit failures, safe receipts, row-count truthfulness, null-token collisions, empty/Unicode/decimal/boolean/UTF16/UTC round trips and denied/unsupported writes. RED preceded implementation and review fixes (row counts/nonmidnight dates). Independent re-review clean; mode/date mutations caught failures and restored. Shared framing/path extraction was separately verified with32 unchanged reader tests. No further simplification justified. Ruff/format/build and documented YAML validate. Atomic visibility is verified; crash durability, source-version linkage and cancellation recovery remain later tasks.

<a id="t010"></a>

### [x] T010: Run a data-only workflow through providers

**Description:** Deliver this workflow capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-workflow.md](../SPEC-workflow.md)

**Acceptance criteria:**

- [x] A validated data config executes source → steps → output in dependency order using provider-owned interfaces.
- [x] Failed dependencies skip consumers and retain completed receipts; required output failure makes the run fail.
- [x] Data-only execution imports no AutoML library; workflow never imports runtime implementations.

**Verification:**

```sh
python3 -m pytest tests/contract/workflow/test_data_run.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T008, T009

**Files likely touched:**

- `src/gmldf/workflow/runner.py`
- `src/gmldf/workflow/providers.py`
- `tests/contract/workflow/test_data_run.py`

**Estimated scope:** Medium (3 files).

**Evidence:**20 workflow contracts and299 full-suite tests pass on the pinned local profile; Ruff/format/build pass. Receipt attribution finding reproduced/fixed/re-reviewed; dependency-skip mutation detected. See docs/workflow.md. No train/infer, cancellation, recovery or external compatibility claim.

<a id="t011"></a>

### [x] T011: Expose local workflow execution

**Description:** Deliver this execution capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] run accepts config/profile/run-id/output-dir and emits the same result as the library, with progress on stderr.
- [x] Exit codes distinguish success, rejection, failure, and confirmed cancellation.
- [x] Paths resolve relative to the config; completed run-id reuse or config mismatch fails without output mutation.

**Verification:**

```sh
python3 -m pytest tests/contract/execution/test_local_cli.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T010

**Files likely touched:**

- `src/gmldf/__main__.py`
- `src/gmldf/execution/local.py`
- `tests/contract/execution/test_local_cli.py`

**Estimated scope:** Medium (3 files).

**Evidence:**16 local CLI contract cases,315 full-suite tests, Ruff/format/build pass. Review fixes and reservedmetadata mutation verified; separate provider-enumeration simplification rechecked with33 affected tests. No unresolved findings.130 mapping verified; actual worker cancellation remains T031. Run-ID namespace is output-dir/run-id.

### Checkpoint C04: After T009, T010, T011

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 05: T012, T013, T014

<a id="t012"></a>

### [x] T012: Prove the complete CSV data path

**Description:** Deliver this recipes capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] A fresh local install reads the synthetic CSV, applies configured steps, and writes the expected output without source edits.
- [x] Changing input/output paths needs config changes only; invalid config produces no business output.
- [x] Quickstart uses actual implemented commands and states supported behavior accurately.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_data_only.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T011

**Files likely touched:**

- `examples/data-only/workflow.yaml`
- `examples/data-only/input.csv`
- `tests/e2e/test_data_only.py`
- `docs/quickstart.md`

**Estimated scope:** Medium (4 files).

**Evidence:**4 real clean-install e2e cases/319 full tests, Ruff/format/build pass. Fresh standardpip wheel/runtime and devbuild verified offline from prepared dependency wheels. Missing Hatchling devdependency reproduced/fixed/re-reviewed. No unresolved findings or skipped checks. See docs/quickstart.md and docs/development.md.

<a id="t013"></a>

### [x] T013: Add a Parquet round trip

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] CSV and Parquet variants yield equivalent declared values/schema for synthetic example records.
- [x] Parquet uses the existing read/write receipts and local atomic publish behavior.
- [x] The selected optional Parquet dependency/version is pinned in the local environment profile.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_parquet.py tests/e2e/test_data_formats.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T012

**Files likely touched:**

- `src/gmldf/data_io/parquet.py`
- `tests/contract/data_io/test_parquet.py`
- `tests/e2e/test_data_formats.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Evidence:**26 nativeParquet contracts,4 CSV/Parquet workflow permutations, cleanCSV-only missingextra rejection/356 total tests; Ruff/format/build pass. PinnedPyArrow26.0.1 installed locally. Storage-dependentNaN, awaredate drift and nullability findings reproduced/fixed/re-reviewed; guardmutations detected. No unresolved findings, skippedchecks or externalhost claims.

<a id="t014"></a>

### [x] T014: Validate one forecasting acceptance fixture

**Description:** Create a synthetic temporal case that exercises the generic forecasting contract without defining library-wide defaults.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] Deterministic synthetic daily data matches the approved date range/cutoffs and contains no copied/customer data.
- [x] Duplicate/missing dates, non-finite targets, invalid frequency, and nonpositive horizons fail explicitly.
- [x] Time ordering, validation/test windows, and origin dates are verified from known expected records.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_forecast_data.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T013

**Files likely touched:**

- `src/gmldf/automl/forecast_data.py`
- `tests/fixtures/automl/sales.csv`
- `tests/unit/automl/test_forecast_data.py`
- `docs/forecasting-fixture.md`

**Estimated scope:** Medium (4 files).

**Evidence:**27 forecastdata tests/383 full tests and required checks pass. Deterministic731-row syntheticfixture,675/28/28 windows and alternate2hour/customcolumncase verified. Missingmodule and3 boundaryfailures reproduced/fixed; complete-gridmutation detected; independentreviewclean. See docs/forecasting-fixture.md; fitting remains T015 onward.

### Checkpoint C05: After T012, T013, T014

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 06: T015, T016, T086

<a id="t015"></a>

### [x] T015: Evaluate a causal baseline forecast

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] The explicitly listed naive candidate uses configured temporal cutoffs and sees training targets only; no baseline is inserted when not listed.
- [x] MAE is recomputable and exactly horizon predictions have ordered expected timestamps.
- [x] Baseline results use core result contracts and include split identity, metric direction, seed, and fit accounting.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_baseline.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T014, T087

**Files likely touched:**

- `src/gmldf/automl/forecasting.py`
- `src/gmldf/automl/candidates/naive.py`
- `tests/contract/automl/test_baseline.py`

**Estimated scope:** Medium (3 files).

**Evidence:**17 native naive-state tests and15 baselineevaluation contracts/421 full tests, Ruff/format/build pass. Onlylisted/policy/cutoff/MAE/seed/fit/split evidence and heldouttarget independence verified. Prediction-score and JSONprecision regressions fixed; fit-leakage mutation detected5 failures. Independentreviewclean. No boundedsearch, workerlimits, fullTrainingResult or durableartifact claim (later tasks).

<a id="t016"></a>

### [x] T016: Fit an ARIMA forecasting candidate

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] The explicitly listed ARIMA candidate validates task/parameter compatibility; omitted ranges will resolve through the default-space provider.
- [x] Real library fits forecast from the origin without held-out target access and preserve the candidate persistence handle.
- [x] Fit/convergence failures are safe candidate failures; dependency/version requirements are recorded.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_arima.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T015

**Files likely touched:**

- `src/gmldf/automl/candidates/arima.py`
- `tests/contract/automl/test_arima.py`
- `pyproject.toml`

**Estimated scope:** Medium (3 files).

**Evidence:** 45 actual ARIMA contracts (native forecasts, convergence failures, immutable metadata, capability preflight and causal MAE);466 full tests, Ruff/format/build pass. Independent final reviews clean after provenance fix; training-on-validation mutation detected and restored. `statsmodels.arima` is a single resolved univariate candidate here; T086 resolves domains and T017/T018 supply search/workers. No full train/CLI/deadline claim.

<a id="t086"></a>

### [x] T086: Resolve versioned default tuning domains

**Description:** Supply per-algorithm default search ranges without expanding the configured candidate list.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Every supported listed algorithm resolves omitted domains from versioned library defaults; valid per-key overrides and fixed values are preserved.
- [x] Unknown keys, invalid types/ranges, incompatible task/metric pairs, and unbounded search limits fail before fitting.
- [x] Resolved spaces/default versions appear in results, and a newly installed/unlisted algorithm never enters search.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_default_spaces.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T016, T087

**Files likely touched:**

- `src/gmldf/automl/default_spaces.py`
- `tests/unit/automl/test_default_spaces.py`
- `docs/tuning.md`

**Estimated scope:** Medium (3 files).

**Evidence:**27 resolver cases/493 full tests, Ruff/format/build pass; valid YAML example executed. Duplicate direct-MLSpec candidate RED fixed by canonical intent validation; conflictguardmutation caught1 failure and restored/rechecked. Independent final review clean; no simplification justified. SearchDomain outputs carry exact resolved domains/version; full TrainingResult linkage remains T019.

### Checkpoint C06: After T015, T016, T086

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 07: T017, T018, T019

<a id="t017"></a>

### [x] T017: Select models with a bounded validation search

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Search uses only explicit algorithm ids and their resolved supported domains; the cap counts a baseline only if listed.
- [x] Ranking uses finite validation scores, metric direction, and declared tie order; test scores cannot alter selection.
- [x] Installed/unlisted algorithms and baselines never fit; listed baselines can win, failures stay visible, and no completed candidate yields no winner.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_search.py tests/unit/automl/test_selection.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T016, T086

**Files likely touched:**

- `src/gmldf/automl/search.py`
- `src/gmldf/automl/selection.py`
- `tests/unit/automl/test_search.py`
- `tests/unit/automl/test_selection.py`

**Estimated scope:** Medium (4 files).

**Evidence:**15 native search and9 selection cases/517 full tests; Ruff/format/build pass. Real equal-MAE ties checked in both candidate orders, global cap includes failures, unlisted baseline cannotfit, test-target mutation leaves selection unchanged. Failure split-provenance gap reproducedRED/fixed; final independent review clean. Trialcapmutation caught2failures and restored/rechecked. Internal search only: hard worker limits/cancellation T018, assessed TrainingResult T019.

<a id="t018"></a>

### [x] T018: Enforce training deadlines and cancellation

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Expiry prevents new fits and supported workers stop on cancellation/deadline, including refit/test stages.
- [x] Controlled-clock tests distinguish candidate failures from fatal policy/auth/shared-data failures.
- [x] Unsupported enforcement modes fail preflight instead of promising a timeout they cannot enforce.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_limits.py tests/integration/automl/test_worker_stop.py tests/unit/automl/test_leakage.py tests/contract/automl/test_refit.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T017

**Files likely touched:**

- `src/gmldf/automl/workers.py`
- `src/gmldf/automl/search.py`
- `tests/unit/automl/test_limits.py`
- `tests/integration/automl/test_worker_stop.py`

**Estimated scope:** Medium (4 files).

**Partial evidence:**33 controlled/search-limit cases and15 real-process tests/565 full tests, Ruff/format/build pass. Exact expiry, context binding, consumed budgets, fatal error classification, process-group cleanup and interrupted-trial evidence verified. Independent final review clean. Actual assessment/refit phase reuse is pending T019/T085; the first criterion and task remain unchecked.

**Completion evidence:**T019 assessment/publication and T085 refit now reuse the same bound budget. Actual active assessment/refit workers stop/reap under consumed-budget expiry/cancellation; no new fit starts at expiry; late publication/monitor failures retain completed references.734 integrated tests and required lint/format/build checks pass; independent reviews clean. CLI cancellation remains separate T031; other host profiles are unverified.

<a id="t019"></a>

### [x] T019: Preserve the evaluated selected pipeline

**Description:** Keep validation selection and untouched assessment attached to the exact evaluated artifact, independently of optional later refit.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] The validation winner is refitted on train+validation, then assessed once on the test window.
- [x] Mutating test targets changes assessment only, never chosen candidate/parameters; future targets cannot change earlier features.
- [x] TrainingResult identifies the same refitted pipeline, cutoff, feature signature, predictions, and separately counted refit.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_refit_assessment.py tests/unit/automl/test_leakage.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T018

**Files likely touched:**

- `src/gmldf/automl/forecasting.py`
- `tests/contract/automl/test_refit_assessment.py`
- `tests/unit/automl/test_leakage.py`

**Estimated scope:** Medium (3 files).

**Evidence:**35 assessment/leakage cases and630 integrated tests pass; Ruff/format/build/diff checks pass. Native naive/ARIMA roundtrips identify the same703-row assessed pipeline, cutoff/signature, predictions, selected validation score, untouched test MAE and separate fit count. Context-injected saver preserves provider boundaries; callbacks remain private/parent-only. Review model/prediction/joint/score/fit and final-ranking drift regressions reproduced RED/fixed before publication. Completed artifacts survive late deadline/cancellation/monitor errors. Sandbox zero-probe EPERM reproduced/diagnosed; conservative present/unconfirmed handling preserves fatal delivery errors,4 guard tests pass and final default-sandbox full suite passes. Final independent review clean; no further simplification justified. Trusted public loading, optional full-data refit and complete training workflow remain later tasks; T018's refit acceptance remains unchecked.

### Checkpoint C07: After T017, T018, T019

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 08: T021, T022, T085

<a id="t021"></a>

### [x] T021: Publish complete local model bundles

**Description:** Deliver this model-lifecycle capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-model-lifecycle.md](../SPEC-model-lifecycle.md)

**Acceptance criteria:**

- [x] Bundle manifests include immutable evaluated/refitted identity, signature, resolved search/default versions, fit cutoff, provenance, metrics, and trial evidence.
- [x] Atomic publish exposes only complete bundles; incomplete/corrupt writes are rejected.
- [x] Core TrainingResult is consumed without importing the AutoML orchestration implementation.

**Verification:**

```sh
python3 -m pytest tests/contract/model_lifecycle/test_local_store.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T005, T009

**Files likely touched:**

- `src/gmldf/model_lifecycle/bundles.py`
- `src/gmldf/model_lifecycle/local.py`
- `tests/contract/model_lifecycle/test_local_store.py`

**Estimated scope:** Medium (3 files).

**Evidence:**18 real local bundle-contract cases/607 full-suite tests, Ruff/format/build and diff checks pass. Missing store RED preceded implementation; archive-version, safe-serialization-error and incomplete-archive gaps reproduced RED/fixed. Atomic corruption/no-clobber, bounded metadata/payloads, separate refit/evaluated reports, private permissions and isolated no-backend/no-AutoML imports verified. Staged-integrity mutation caught its regression and source restored/rechecked. Independent review clean; no additional simplification justified. Native serializer/trust/load and durable T019 integration remain T022/T019.

<a id="t022"></a>

### [x] T022: Load trusted forecasting pipelines

**Description:** Deliver this model-lifecycle capability through the provider contracts, keeping previously completed paths working.

**Implementation slices:** explicit source trust; bounded archive decoding; compatible native loading; public signature-checked Predictor. Each slice was implemented, tested and reviewed separately.

**Spec:** [SPEC-model-lifecycle.md](../SPEC-model-lifecycle.md)

**Acceptance criteria:**

- [x] Naive and ARIMA bundles reload with matching predictions within approved tolerance and unchanged feature/cutoff identity.
- [x] Untrusted origins, missing preprocessing, incompatible dependencies/signatures, and checksum errors fail before deserialization; evaluation scores identify only the evaluated artifact.
- [x] Checksums are not treated as a trust decision; no hidden refit occurs on load or invalid inference input.

**Verification:**

```sh
python3 -m pytest tests/contract/model_lifecycle/test_roundtrip.py tests/unit/model_lifecycle/test_trust.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T021, T019

**Files likely touched:**

- `src/gmldf/model_lifecycle/serializers.py`
- `src/gmldf/model_lifecycle/predictor.py`
- `tests/contract/model_lifecycle/test_roundtrip.py`
- `tests/unit/model_lifecycle/test_trust.py`

**Estimated scope:** Medium (4 files).

**Evidence:**52 native/public roundtrip and12 trust tests, plus bounded decoding contracts;715 full-suite tests and Ruff/format/build/diff checks pass. Missing APIs reproduced RED before each slice. Review found frequency/grid, optimizer-setting and timezone consistency gaps; regressions reproduced RED/fixed and final independent review clean. Exact original naive/ARIMA predictions, dependency/signature/preprocessing rejection before native execution, separate pickle permission, no hidden fit, distinct evaluated/refit report identity and fresh-process no-orchestration imports verified. No additional simplification justified. Local CPython3.11.18 macOS arm64 evidence only; workflow/refit APIs and remote profiles remain pending.

<a id="t085"></a>

### [x] T085: Refit the selected pipeline only when configured

**Description:** Implement the confirmed optional full-data refit while preserving evaluated model identity and assessment evidence.

**Implementation slices:** selected full-data fit/publication and accounting; failure/budget regression checks; real CSV/YAML provider composition and documentation.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Default false returns the evaluated model; true fits only the selected configuration on all eligible supplied training-run data and returns a distinct refitted model.
- [x] Retain both immutable artifact identities and the original report; scores never imply refitted performance, and forecast cutoffs reflect each artifact's fitted data.
- [x] Requested refit obeys the same overall deadline, fails visibly if incomplete, and never triggers another search or ordinary-inference refit.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_refit.py tests/e2e/test_refit_pipeline.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T019, T022

**Files likely touched:**

- `src/gmldf/automl/refit.py`
- `src/gmldf/model_lifecycle/bundles.py`
- `tests/contract/automl/test_refit.py`
- `tests/e2e/test_refit_pipeline.py`

**Estimated scope:** Medium (4 files).

**Evidence:**17 real refit contracts plus2 CSV/config provider e2e cases;734 full-suite tests and Ruff/format/build/diff checks pass. Initial missing-module and incompatible pipeline-intent tests reproduced RED/fixed. Actual naive/ARIMA full-data models reload with unchanged selected parameters and new cutoff; evaluated bytes/report/test predictions remain unchanged. Expiry, cancellation, context/allowance binding, saver failure and late monitor errors preserve truthful completed references; active owned workers are stopped/reaped. Final independent review clean; no useful simplification. CLI training composition remains T020.

### Checkpoint C08: After T021, T022, T085

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 09: T020, T023, T024

<a id="t020"></a>

### [x] T020: Compose a training workflow

**Description:** The fake is confined to tests; the production path requires a real supplied lifecycle provider and never reports success with a stub.

**Spec:** [SPEC-workflow.md](../SPEC-workflow.md)

**Acceptance criteria:**

- [x] Training uses the explicit engine/task/candidates/metric, then exports predictions and distinct evaluated/optional-refit references through core contracts.
- [x] Model lifecycle is invoked through its declared interface using a contract fake until the concrete store is ready.
- [x] Mandatory assessment/save/output failures prevent a successful run; unsupported ML config fails before reads.

**Verification:**

```sh
python3 -m pytest tests/contract/workflow/test_training.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T019, T011, T085

**Files likely touched:**

- `src/gmldf/workflow/runner.py`
- `src/gmldf/workflow/providers.py`
- `tests/contract/workflow/test_training.py`

**Estimated scope:** Medium (3 files).

**Evidence:**35 training-provider/workflow contracts plus7 local training CLI cases;814 full-suite tests and Ruff/format/build/diff checks pass. Real CSV pipelines and CLI cover naive/ARIMA, both returned-model policies, immutable publication, untouched prediction exports, safe partial artifacts/trials and mandatory failure states. Independent coordinator/runtime review findings reproduced RED and fixed; final review clean. No useful further simplification. Other task/backend profiles remain separately scoped in the backlog.

<a id="t023"></a>

### [x] T023: Run inference from an immutable bundle

**Description:** Deliver this workflow capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-workflow.md](../SPEC-workflow.md)

**Acceptance criteria:**

- [x] Inference loads the chosen immutable pipeline, validates feature input, and writes predictions without any fit call.
- [x] Forecasting emits the requested horizon from the selected artifact's actual fit cutoff; evaluated and optional full-data-refitted models can have different origins.
- [x] Missing model/features, cancelled work, and required output failures produce truthful run states.

**Verification:**

```sh
python3 -m pytest tests/contract/workflow/test_inference.py tests/unit/workflow/test_feature_signature.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T022, T020

**Files likely touched:**

- `src/gmldf/workflow/runner.py`
- `tests/contract/workflow/test_inference.py`
- `tests/unit/workflow/test_feature_signature.py`

**Estimated scope:** Medium (3 files).

**Evidence:**23 inference/feature contracts, four real model/format workflows, evaluated/refit-origin e2e checks and eight new CLI/trust-argument cases;880 full tests and Ruff/format/build/diff pass. URI resolution pins immutable identity before loading/ingestion; strict prediction follows validated batch-feature refinement, with no fit calls. Missing models/features, stopped synchronous work and required outputs preserve truthful states. Default-denied roots and separate pickle permission are explicit. Pure rejections exit2; mixed execution failures exit1. Final independent review clean; no useful simplification.

<a id="t024"></a>

### [x] T024: Deliver the local forecasting recipe

**Description:** Deliver this recipes capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] Complete forecast train/infer configs explicitly choose engine/task/algorithms/metric and retain immutable evaluated/refitted identities without source edits.
- [x] CSV/Parquet variants match within 1e-6 relative/absolute tolerance, with leaderboard, baseline, metrics, manifest, and predictions.
- [x] Saved MAE and 28-date windows are independently recomputable; future inference follows the approved artifact cutoff.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_forecasting.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T023, T013

**Files likely touched:**

- `examples/forecasting/workflow.yaml`
- `examples/forecasting/inference.yaml`
- `tests/e2e/test_forecasting.py`
- `docs/forecasting.md`

**Estimated scope:** Medium (4 files).

**Evidence:**Four recipe e2e cases verify CSV/Parquet training/inference for default and full-data-refit policies, explicit candidates/domains, complete bundle/leaderboard evidence, independent MAE and exact28date origins. Standard-library generator CSV mode blocks optional imports; exclusive writes cannot replace existing inputs. Numerical parity meets1e-6 relative/absolute tolerance.880 full tests and Ruff/format/build/diff pass; independent review clean, no useful simplification.

### Checkpoint C09: After T020, T023, T024

- [x] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [x] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [x] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 10: T025, T026, T027

<a id="t025"></a>

### [x] T025: Harden workflow failure and retry semantics

**Description:** Deliver this workflow capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-workflow.md](../SPEC-workflow.md)

**Acceptance criteria:**

- [x] Injected failures at every stage skip dependants and preserve committed/partial output receipts.
- [x] Completed run-id/config reuse and ambiguous append retries are blocked; multiple sinks never imply a transaction.
- [x] Cancellation is terminal only when work actually stops; missing required tracking/artifact completion cannot masquerade as success.

**Verification:**

```sh
python3 -m pytest tests/unit/workflow/test_failure_matrix.py tests/contract/workflow/test_retries.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T024

**Files likely touched:**

- `src/gmldf/workflow/state.py`
- `src/gmldf/workflow/runner.py`
- `tests/unit/workflow/test_failure_matrix.py`
- `tests/contract/workflow/test_retries.py`

**Estimated scope:** Medium (4 files).

**Evidence:**914 full tests and Ruff/format/build/diff checks pass. Native pre-/post-/uncertain publication faults preserve distinct receipts and only verified references for evaluated/refit roles, for direct and workflow surfaces. Shared failure contract keeps generic commit IDs separate from local hashes; required failures cannot be swallowed into success. Six-position failure matrix and real failed-attempt/append checks verify skipping, independent commits and no retries. Confirmed pure preflight cancellation returns a terminal state without business reads; unsupported required tracking rejects. Actual tracking and general invocation signals/deadlines remain their separate tasks. Final independent review clean; no further simplification justified.

<a id="t026"></a>

### [x] T026: Record safe, useful run events

**Description:** Deliver this core-contracts capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Stage/trial/output events carry timestamps, durations, identities, progress, safe reasons, and completion states.
- [x] Sentinel secrets in URLs, provider exceptions, manifests, and CLI output are redacted; raw records are excluded by default.
- [x] Events retain enough provenance to distinguish config, code, environment, dataset version, and runtime.

**Verification:**

```sh
python3 -m pytest tests/contract/core/test_events.py tests/e2e/test_redaction.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T025

**Files likely touched:**

- `src/gmldf/core/events.py`
- `src/gmldf/workflow/runner.py`
- `tests/contract/core/test_events.py`
- `tests/e2e/test_redaction.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-18):** 386 core/lifecycle checks and 44 event/training-CLI/clean-install checks pass; workflow suite 83 and search suite 16 pass. Run/stage/trial/output events, fingerprints, safe bounded sink failures, JSONL and CLI privacy implemented. Integrated run exposed generated prediction aliases rejected by the event schema; regression reproduced and corrected, affected paths rechecked. Full integrated recheck follows API work. Separate review deferred at user request.

<a id="t027"></a>

### [x] T027: Verify a clean local installation milestone

**Description:** Pin one tested local environment and exercise the implemented paths; this milestone alone does not complete first-release scope.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] A clean environment builds/installs the pinned example profile and runs data/train/infer from documented commands.
- [x] Base-install import isolation and full negative acceptance scenarios pass without cloud credentials.
- [x] Evidence marks only exercised combinations verified; business accuracy is not inferred from synthetic data.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_clean_install.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T026

**Files likely touched:**

- `tests/e2e/test_clean_install.py`
- `docs/quickstart.md`
- `docs/compatibility.md`
- `requirements/local.txt`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-18):** Fresh standard-pip base and constrained local environments pass pip check, isolated wheel imports, offline validate, missing pandas rejection, real CSV data and Parquet naive/ARIMA training/trusted inference with default-denied model reads. Requirements resolution and wheelhouse preparation documented. CPython3.11.18/macOS arm64 only; synthetic execution does not establish business accuracy. Review deferred.

### Checkpoint C10: After T025, T026, T027

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 11: T028, T029, T030

<a id="t028"></a>

### [x] T028: Demonstrate user-owned container invocation

**Description:** Provide a reproducible example that invokes the installed library inside a user-launched container; no image publishing or launch management is added to the library.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] A generic example image invokes the same installed Python/CLI package with read-only config and writable durable outputs.
- [x] Image identity/dependency profile is recorded; secrets/customer inputs/build caches are excluded.
- [x] A user-launched local container smoke test verifies the supported invocation and resource ownership.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_container.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T027, T002

**Files likely touched:**

- `examples/environments/container/Dockerfile`
- `.dockerignore`
- `tests/integration/execution/test_container.py`
- `docs/container.md`

**Estimated scope:** Medium (4 files).

**Implementation checkpoint (2026-11-18):** Nonroot example image, allowlisted build context, durable read-only input/writable output invocation and real-daemon acceptance test implemented. Docker info fails because local daemon socket is absent. Build/Linux dependency resolution/smoke evidence blocked, so task remains unchecked.

**Acceptance evidence (2026-12-01):** Started the installed Docker Desktop; engine29.9.2 is available. The unchanged real-daemon integration test passes (1 test,261.82s) on Linux ARM64. Installed package, nonroot/read-only/network-disabled execution, exact synthetic CSV and durable RunResult verified; actual image/runtime identity recorded in docs/evidence/container-invocation.md. Only the uniquely owned test image was removed. Earlier daemon blocker is resolved; Kubernetes and Linux model-fit gates remain separate.

<a id="t029"></a>

### [x] T029: Accept an existing host context

**Description:** Define current-process context injection and ownership for sessions, credential references, outputs, limits, and cancellation.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] Python callers may pass an existing engine session and compatible host context without notebook globals.
- [x] Host-owned resources are not unexpectedly stopped or reconfigured; library-owned resources are cleaned up.
- [x] Context/capability validation performs no remote launch, provisioning, or silent engine selection.

**Verification:**

```sh
python3 -m pytest tests/unit/execution/test_host_context.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T011, T002

**Files likely touched:**

- `src/gmldf/execution/context.py`
- `tests/unit/execution/test_host_context.py`
- `docs/python-api.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-18):** 65 host-context/API/CLI/install/search checks pass, with 5 context and 7 public API cases written RED first. Public config forms share CLI invocation/provider/workflow path; no backend eager imports, no job-control API, explicit policy/permissions, private session binding and worker stripping. Real injected Spark/DuckDB engine sessions remain verified by their later provider tasks; pandas rejects session injection. Separate review deferred.

<a id="t030"></a>

### [x] T030: Expose the public Python invocation API

**Description:** Share one validation/provider/workflow path between Python callers and the existing local CLI.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] run(config, context=...) accepts the documented config inputs and returns the same RunResult as CLI execution.
- [x] Missing extras, invalid config, unsupported combinations, and library failures retain the same structured semantics.
- [x] The public API/CLI exposes no remote submit, job-status, or remote cancel operations.

**Verification:**

```sh
python3 -m pytest tests/contract/execution/test_python_api.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T029, T023

**Files likely touched:**

- `src/gmldf/__init__.py`
- `src/gmldf/execution/api.py`
- `src/gmldf/__main__.py`
- `tests/contract/execution/test_python_api.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-18):** 65 host-context/API/CLI/install/search checks pass, with 5 context and 7 public API cases written RED first. Public config forms share CLI invocation/provider/workflow path; no backend eager imports, no job-control API, explicit policy/permissions, private session binding and worker stripping. Real injected Spark/DuckDB engine sessions remain verified by their later provider tasks; pandas rejects session injection. Separate review deferred.

### Checkpoint C11: After T028, T029, T030

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 12: T031, T032, T033

<a id="t031"></a>

### [x] T031: Honor process cancellation and resource ownership

**Description:** Propagate deadlines/cancellation for this library invocation without managing the external platform's jobs.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] Python/CLI cancellation and deadlines stop supported library-owned workers before reporting cancelled.
- [x] Caller-owned sessions survive cancellation/failure and shared providers receive safe deadline context.
- [x] No job-management SDK calls are made; externally launched job lifecycle remains the caller's responsibility.

**Verification:**

```sh
python3 -m pytest tests/contract/execution/test_process_cancellation.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T030, T018

**Files likely touched:**

- `src/gmldf/execution/context.py`
- `src/gmldf/execution/local.py`
- `tests/contract/execution/test_process_cancellation.py`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** 9 focused cases and 970 native integrated tests pass. Actual CLI SIGTERM observes a real isolated training PID, confirms exit before cancellation/exit130, and preserves result metadata. Scoped signal restoration; strict callback cancellation; earlier host/config deadlines; safe unrepresentable timeout rejection; explicit unsupported memory cap; preflight train stops before ingestion. Synchronous host-owned calls are cooperative between/after actions, not forcibly interrupted. Review deferred.

<a id="t032"></a>

### [ ] T032: Verify user-launched Kubernetes invocation

**Description:** Exercise the pip-installed library inside an existing user-managed container workload; the library does not create or control the job.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [ ] Local container and user-launched Kubernetes use the same image/data/config/seed and match supported example output within tolerance.
- [ ] Outputs persist outside the process; library-owned deadlines/cancellation behave as declared.
- [ ] Record host/image/installation evidence and confirm library calls make no provisioning or job-management requests.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_portability.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: an existing authorized test host and user-managed launch are required; no cluster creation, SDK submission, or registry publishing is implied.

**Dependencies:** T028, T031

**Files likely touched:**

- `tests/e2e/test_portability.py`
- `examples/environments/kubernetes/job.yaml`
- `docs/evidence/kubernetes-invocation.md`

**Estimated scope:** Medium (3 files).

**Coding checkpoint (2026-11-19):** Manifest and caller-launched artifact comparison present; no cluster/image/PVC/output evidence available. Real portability and host signal tests remain unverified; no workloads submitted.

<a id="t033"></a>

### [ ] T033: Review the first integrated development milestone

**Description:** Review currently completed data/forecast/save/load/host paths without presenting this subset as the library's first release.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [ ] Trace completed milestone behavior to passing evidence and retain incomplete connector/engine/task requirements.
- [ ] Implemented data/train/infer examples and safe-failure checks run without source edits.
- [ ] Review records milestone progress only; first-release acceptance still requires all named capabilities and all four task families.

**Verification:**

```sh
python3 -m pytest tests/unit tests/contract tests/e2e/test_data_only.py tests/e2e/test_forecasting.py -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T032

**Files likely touched:**

- `docs/evidence/development-milestone.md`
- `docs/quickstart.md`
- `docs/compatibility.md`
- `tasks/todo.md`

**Estimated scope:** Medium (4 files).

### Checkpoint C12: After T031, T032, T033

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 13: T034, T035, T036

<a id="t034"></a>

### [x] T034: Specify common transformation semantics

**Description:** Keep existing implemented-backend tests passing; newly defined cases are consumed when each backend lands, not added as skipped tests.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Contract cases define null filtering/join keys, duplicate keys, ordering, time zones, decimal precision, casts, and empty data.
- [x] Each common operation has expected values/schema or an explicit unsupported case.
- [x] Contract cases avoid engine-specific expressions and provide the comparison rules needed for parity.

**Verification:**

```sh
python3 -m pytest tests/contract/processing -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T008

**Files likely touched:**

- `docs/processing-semantics.md`
- `tests/contract/processing/cases.py`
- `tests/fixtures/processing/edge_cases.json`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** Shared backend-neutral fixture/doc defines row and relational/null/ordering/timezone/precision semantics and explicit unsupported cases.16 actual row cases plus6 invalid-parameter checks and existing provider tests pass (54 processing,89 connected processing/workflow/API/clean data install).11RED cases preceded rename/filter/fill and lossless integer-cast guard. Source frames remain unchanged; no eval/SQL dispatch. Build/lint/format/diff pass. Relational implementation remains T036, other engine parity remains later tasks; separate review deferred.

<a id="t035"></a>

### [x] T035: Extend pandas row transformations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Rename, filter, and constant-fill implement the declared contract and parameter validation.
- [x] Null predicates, missing columns, type errors, and explicit ordering match shared cases.
- [x] Only approved operations dispatch; no backend-specific SQL is claimed portable.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_pandas_rows.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T034

**Files likely touched:**

- `src/gmldf/processing/pandas.py`
- `tests/contract/processing/test_pandas_rows.py`

**Estimated scope:** Small (2 files).

**Evidence (2026-11-19):** Shared backend-neutral fixture/doc defines row and relational/null/ordering/timezone/precision semantics and explicit unsupported cases.16 actual row cases plus6 invalid-parameter checks and existing provider tests pass (54 processing,89 connected processing/workflow/API/clean data install).11RED cases preceded rename/filter/fill and lossless integer-cast guard. Source frames remain unchanged; no eval/SQL dispatch. Build/lint/format/diff pass. Relational implementation remains T036, other engine parity remains later tasks; separate review deferred.

<a id="t036"></a>

### [x] T036: Support pandas joins and aggregates

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Configured named-input joins and grouped aggregates use explicit keys, join type, aggregation, and schema.
- [x] Duplicate/null join keys, empty groups, decimal precision, and unspecified row order match shared cases.
- [x] Unsupported operation/type pairs reject before output publication.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_pandas_relational.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T035

**Files likely touched:**

- `src/gmldf/processing/pandas.py`
- `tests/contract/processing/test_pandas_relational.py`

**Estimated scope:** Small (2 files).

**Evidence (2026-11-19):** 18 relational contracts and actual CSV named-input workflow pass; 156 connected processing/workflow checks pass, plus build/lint/format/diff.11 initial RED cases preceded grouped sum/count/mean/min/max and two named-input joins; additional RED regressions protect exact int64 outer joins and preflight output names. Null keys never match; duplicates multiply; empty/all-null groups, suffix collisions, integer overflow and explicit decimal rejection verified. Shared protocol/caller/docs updated; source frames unchanged. Native integrated recheck follows next feature slice; separate review deferred.

### Checkpoint C13: After T034, T035, T036

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 14: T037, T038, T039

<a id="t037"></a>

### [x] T037: Build causal forecasting features

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Configured lags/rolling features observe prior values only and respect series groups and cutoff.
- [x] Mutating future targets cannot alter past features; missing-history behavior is explicit.
- [x] Feature signatures preserve order/types and reject incompatible forecasting inputs.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_causal_features.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T036, T019

**Files likely touched:**

- `src/gmldf/processing/forecast_features.py`
- `tests/contract/processing/test_causal_features.py`

**Estimated scope:** Small (2 files).

**Evidence (2026-11-19):** 14RED→14 causal feature cases pass;86 processing tests pass. Group-local observation lags and shifted complete rolling means, explicit aware cutoff and null/drop/error history policy; future-target mutation cannot alter prior values, and schemas/order persist without mutation. Duplicate/unordered/naive/nonfinite/colliding inputs reject. This is a data-preparation capability, not exogenous support in existing univariate trainers. Review deferred; integrated recheck follows.

<a id="t038"></a>

### [x] T038: Fit reusable preprocessing inside a training fold

**Description:** Choose only transformations needed by the classification example; feature selection can follow through the same contract.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Approved imputers/encoders/scalers/feature selectors fit only training rows and expose a stable persisted feature signature.
- [x] Validation-only categories/extreme values do not affect statistics; inference uses stored policies and never refits.
- [x] Serialization/reload preserves signature and transformed values; optional full-data refit learns a distinct preprocessing instance without mutating evaluated statistics.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_fitted_preprocessing.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T036, T022

**Files likely touched:**

- `src/gmldf/processing/preprocessing.py`
- `tests/contract/processing/test_fitted_preprocessing.py`
- `pyproject.toml`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** 15 fitted-preprocessing and101processing checks pass;1040native integrated tests pass (1external portability case deselected). Imputation/encoding/scaling/variance selection fit only supplied train data; unknown categories/extreme validation values cannot alter fitted state; transform never refits, serialized owned state and independent full-data refit preserve evaluated state. New sklearn1.9.1 optional extra independently installs from the wheel via standard pip/constraints, pip check and isolated imports pass. Build/lint/format/diff pass. Standalone provider integration into non-forecast ML workflows remains T046 onward. Separate review deferred.

<a id="t039"></a>

### [x] T039: Add Polars row operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Select/rename/cast/filter/fill/sort pass the shared row-operation cases using real Polars.
- [x] Optional import isolation and actionable missing-dependency errors hold.
- [x] No conversion to pandas is used to conceal unsupported behavior.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_polars_rows.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T035

**Files likely touched:**

- `src/gmldf/processing/polars.py`
- `tests/contract/processing/test_polars_rows.py`
- `pyproject.toml`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** Native Polars2.1.0/runtime32 row provider passes19 shared/isolation cases;122processing checks pass. Portable parameter models extracted without behavioral change (86existing pandas/causal cases pass). Fresh standard-pip base install yields useful missing-Polars extra hint; adding the constrained polars extra passes pip check/imports with no pandas/NumPy/Arrow installed. No conversion through pandas. Build/lint/format/diff pass. T040 relational and native I/O/public-factory composition remain separate unfinished slices; other hosts unverified. Separate review deferred.

### Checkpoint C14: After T037, T038, T039

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 15: T040, T041, T042

<a id="t040"></a>


**Composition evidence (2026-11-19):** Native Polars CSV/public Python/CLI binding now implemented:198connected and1088native integrated tests pass (1external portability case deselected). Date/boolean/UTC, null collisions, atomic receipts, append preflight and backend import isolation verified. Dedicated config-only example uses Polars with no pandas dependency. Parquet/ML Polars combinations still reject explicitly.
### [x] T040: Add Polars relational operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Join/group/aggregate pass shared relational cases with documented null/duplicate/type semantics.
- [x] Schema and order comparisons use declared semantics rather than accidental backend output order.
- [x] Unsupported operations remain explicitly unsupported in capability declarations.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_polars_relational.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T039, T036

**Files likely touched:**

- `src/gmldf/processing/polars.py`
- `tests/contract/processing/test_polars_relational.py`

**Estimated scope:** Small (2 files).

<a id="t041"></a>

**Evidence (2026-11-19):** 10RED→14 native Polars relational cases pass;138 processing tests pass. Shared joins/groups preserve null/duplicate/empty/type/precision semantics, explicit suffixes and unchanged inputs; no pandas conversion. Int128 sum intermediate plus strict int64 output rejects overflow, decimal arithmetic rejects explicitly. Shared boolean-number coercion case reproduced2RED and fixed in both native providers. Build/lint/format/diff pass. Native CSV/public runtime composition next; last full suite1040 predates Polars, integrated recheck follows composition. Review deferred.

### [x] T041: Add DuckDB row operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Common row operations pass shared cases against real DuckDB relations.
- [x] SQL translation uses validated identifiers/parameters and records its dialect.
- [x] Engine-specific SQL requires explicit policy/capability and is not mislabeled portable.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_duckdb_rows.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T035

**Files likely touched:**

- `src/gmldf/processing/duckdb.py`
- `tests/contract/processing/test_duckdb_rows.py`
- `pyproject.toml`

**Estimated scope:** Medium (3 files).

<a id="t042"></a>

**Evidence (2026-11-19):** 20initialRED→23native row cases pass;161processing checks pass. Typed SQL generation quotes identifiers/scalars, hostile-name/value regression leaves sentinel table intact; native materialization freezes results and catches cast errors, no dataframe conversion. Caller connection/timezone stay unchanged, UTC instants compare exactly. Actual aware fetch requires pinned pytz2026.6. Fresh standard-pip base then DuckDB2.0.0 extra installs independently with useful missing hint/pip check, no pandas/numpy/Arrow/Polars. Build/lint/format/diff pass. Runtime I/O ownership binding remains a separate composition slice; full native1088 precedes DuckDB. Review deferred.


**Runtime composition evidence (2026-11-19):** Native CSV and public Python/CLI now pass with no dataframe backend imports. Owned in-memory connection opens after preflight with native external SQL access disabled; closes on success/failure/cancel. Borrowed database uses scoped duplicate cursor without closing/reconfiguring parent or consuming pending results; cursor-local state is independent and actual timezone is recorded. Typed bound arrays, UTC timestamp output, atomic receipts and append rejection verified.1137native tests/219connected checks and build/lint/format/diff pass,1external portability case deselected.
### [x] T042: Add DuckDB relational operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Join/group/aggregate pass common cases without implicit pandas materialization.
- [x] Decimals, null-key joins, duplicate keys, and ordering have the documented outcomes.
- [x] Unsupported schema/type combinations produce actionable errors.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_duckdb_relational.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T041, T036

**Files likely touched:**

- `src/gmldf/processing/duckdb.py`
- `tests/contract/processing/test_duckdb_relational.py`

**Estimated scope:** Small (2 files).

**Evidence (2026-11-19):** 10RED→15real DuckDB relational cases pass;176processing checks pass. Native named joins/grouped sum/count/mean/min/max, multiple/null/duplicate keys, schema/ordering rules, null/all-null/empty groups, unchanged source/session, collision-free suffixes, exact integer values and overflow/decimal rejections verified. No pandas/Arrow conversion; strict casts and shared parameter contracts retained. Build/lint/format/diff pass. Runtime I/O/ownership composition follows; full native1088 precedes DuckDB, final integrated recheck follows composition. Separate review deferred.

### Checkpoint C15: After T040, T041, T042

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 16: T043, T044, T045

<a id="t043"></a>

### [x] T043: Add Spark row operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Common row operations pass real Spark tests using a pinned supported Python/Java/Spark profile.
- [x] No Spark/Databricks import is required by base or pandas installs.
- [x] ANSI casts/time-zone differences are normalized where promised or recorded as unsupported.

**Verification:**

```sh
python3 -m pytest tests/integration/processing/test_spark_rows.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T035, T002

**Files likely touched:**

- `src/gmldf/processing/spark.py`
- `tests/integration/processing/test_spark_rows.py`
- `pyproject.toml`
- `requirements/spark.txt`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** 22 expected missing-engine RED checks preceded native Spark row operations.24 real JVM cases pass both in the development environment and an isolated standard-pip wheel profile without pandas/NumPy/Arrow/Polars/DuckDB. Pinned PySpark4.3.0/Py4J0.10.9.9, CPython3.11.18 and Temurin21.0.13.1+2 (official archive SHA25648067f2b7c958ed104a9d8a5749be7d25220b0a356b4d2d1bcfaab3e16ad0b14 verified). Invalid cast behavior tested with ANSI true/false; explicit UTC temporal boundary and unchanged caller settings verified. No lifecycle creation/stop or row collection in the provider; distribution ordering documented. Build/lint/format/diff pass. Spark SQL/Connect/pandas API and public CSV factory composition are not claimed by this slice.

<a id="t044"></a>

### [x] T044: Add Spark relational operations

**Description:** Deliver this processing capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] Join/group/aggregate match declared shared cases on real Spark dataframes.
- [x] No collect/toPandas occurs for relational work; schema/precision/null behavior is tested.
- [x] Distributed order is treated as unspecified unless explicitly sorted.

**Verification:**

```sh
python3 -m pytest tests/integration/processing/test_spark_relational.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T043, T036

**Files likely touched:**

- `src/gmldf/processing/spark.py`
- `tests/integration/processing/test_spark_relational.py`

**Estimated scope:** Small (2 files).

**Evidence (2026-11-19):** 12 expected unsupported-operation RED cases preceded native joins/aggregates.41 combined real JVM checks pass, including explicit guards against collect/toPandas/toLocalIterator in both relational paths, duplicate/null/multiple keys, output suffix collisions, exact2**60+1 integers, empty/all-null groups, sum/count/mean/min/max and overflow under either ANSI setting.539 connected unit/processing/execution regressions passed after T043. Build/lint/format/diff pass; caller lifecycle/settings stay owned by caller. No remote platform evidence claimed.

<a id="t045"></a>

### [x] T045: Allow only explicit bounded training transfers

**Description:** Implement the confirmed cross-engine ML boundary with safe supported routes; do not build every possible engine pair.

**Spec:** [SPEC-processing.md](../SPEC-processing.md)

**Acceptance criteria:**

- [x] An explicit source/target route with positive row/byte limits is required; disabled/unlisted routes never materialize data.
- [x] Unknown-size or oversized distributed-to-local requests reject before collection unless a bounded protocol can enforce both limits.
- [x] Supported routes preserve schemas, record materialization, and allow otherwise compatible listed algorithms; unsafe requests never silently switch engine.

**Verification:**

```sh
python3 -m pytest tests/contract/processing/test_transfers.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T040, T042, T044

**Files likely touched:**

- `src/gmldf/processing/transfers.py`
- `tests/contract/processing/test_transfers.py`
- `tests/e2e/test_transfer.py`
- `docs/processing-semantics.md`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** 11missing-providerRED cases and2missing-workflow-compositionRED cases preceded the explicit local Polars→pandas route.15focused checks pass both in development and an independent standard-pip transfer profile (`pip check` clean). Actual frame height/nativebytes/Arrowlogicalbytes enforced before pandas construction, disabled/unlisted/distributed routes reject before handle access; schema/precision/UTC/null/provenance and target-engine materialization event verified. Real naive training returns independent testMAE1.5; overlimit skips training/prediction but preserves independent native CSV output. Source processing and prediction writers remain bound to their actual engines. The runnable transferred forecasting example also completed3listednaive/ARIMA trials.1152native integrated tests pass in191.10s (1external portability case deselected), plus41realSpark checks separately; lint/format/build/diff pass. Classification RED tests prepared after this snapshot are the next slice and not part of that passed suite.

### Checkpoint C16: After T043, T044, T045

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 17: T046, T047, T048

<a id="t046"></a>

### [x] T046: Implement explicit classification evaluation

**Description:** Provide a first-release classification protocol; synthetic examples choose their own metric/candidates rather than setting library-wide defaults.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Validate an explicit classification task, compatible configured metric, and user algorithm list; no task/metric/candidate inference.
- [x] Stratified holdout separates train/validation/test, validates labels/class support, and fits preprocessing only within training.
- [x] Selection/refit/test reuses the existing metric-direction, budget, failure, and immutable-result contracts.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_classification_protocol.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Record concrete candidate variants and assessment semantics as technical compatibility choices; users still explicitly configure task/candidates/metric.

**Dependencies:** T038, T017

**Files likely touched:**

- `src/gmldf/automl/classification.py`
- `tests/unit/automl/test_classification_protocol.py`
- `SPEC-automl.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** Explicit stratified protocol and sklearn prior/logistic candidates integrated with fold-local preprocessing, versioned domains, validation-only bounded worker trials, untouched test assessment, shared immutable TrainingResult and distinct full-data refit.16protocol/6config/11nativecandidate/6training/12trustedlifecycle checks and4public pandas/Polars-transfer recipe cases verify the relevant boundaries.314connected AutoML checks and final1207native integrated tests pass (1external portability case deselected); build/lint/format/diff pass. A clean standard-pip sklearn-only environment passes25candidate/lifecycle/pandas-recipe checks with no Arrow/Polars/DuckDB/Spark/statsmodels installed (2Polars cases deliberately deselected for that profile). No separate review performed.

<a id="t047"></a>

### [x] T047: Fit scikit-learn classification candidates

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Explicitly listed baseline/estimator train and predict through existing candidate contracts with validated search spaces. Its default search domains are registered and overridable.
- [x] Returned predictions/probabilities match metric requirements; invalid label/candidate pairs fail before fitting.
- [x] Reloaded full pipelines preserve predictions and feature signature without test-set selection.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_sklearn_classification.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T046, T018, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/sklearn_classification.py`
- `tests/contract/automl/test_sklearn_classification.py`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** Explicit stratified protocol and sklearn prior/logistic candidates integrated with fold-local preprocessing, versioned domains, validation-only bounded worker trials, untouched test assessment, shared immutable TrainingResult and distinct full-data refit.16protocol/6config/11nativecandidate/6training/12trustedlifecycle checks and4public pandas/Polars-transfer recipe cases verify the relevant boundaries.314connected AutoML checks and final1207native integrated tests pass (1external portability case deselected); build/lint/format/diff pass. A clean standard-pip sklearn-only environment passes25candidate/lifecycle/pandas-recipe checks with no Arrow/Polars/DuckDB/Spark/statsmodels installed (2Polars cases deliberately deselected for that profile). No separate review performed.

<a id="t048"></a>

### [x] T048: Prove generic classification acceptance

**Description:** Classification is equal-status first-release scope, using the same public contracts as the other tasks.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] Synthetic binary classification completes config-driven train/save/load/infer using existing public workflow/lifecycle contracts.
- [x] Tests prove fold-local preprocessing and no inference fit calls, including an unseen-category case.
- [x] Metrics, immutable bundle identities, failures, and any explicitly listed baseline appear in evidence without use-case-specific source edits.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_classification.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T047, T024

**Files likely touched:**

- `examples/classification/workflow.yaml`
- `examples/classification/inference.yaml`
- `tests/e2e/test_classification.py`
- `docs/classification.md`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** Complete static synthetic classification recipe through CLI/Python, train/save/load/infer and both evaluated/refit policies;4pandas/explicitPolars-transfer cases pass. Persisted immutable identities, class/probability mapping, only-listed baseline/logistic evidence, fold-local/unseen-category behavior and inference with native fit methods forbidden are verified.1207native integrated checks pass in230.22s (1external portability case deselected); clean sklearn-only pip environment passes25related checks with no Arrow or unrelated engines/models. Build/lint/format/diff pass. Regression protocol tests prepared after the integrated snapshot are not part of that passed count.

### Checkpoint C17: After T046, T047, T048

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 18: T049, T050, T051

<a id="t049"></a>

### [x] T049: Implement explicit regression evaluation

**Description:** Provide regression assessment for the first release; example choices do not become implicit metric or algorithm defaults.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Require an explicit regression task, compatible metric, and nonempty configured algorithm list.
- [x] Numeric-target validation, holdout separation, metric direction, and test isolation use shared contracts.
- [x] Non-finite labels/scores and mismatched candidate tasks fail explicitly.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_regression_protocol.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Record small supported candidate variants and assessment details; do not infer user metric/task/algorithm choices.

**Dependencies:** T046

**Files likely touched:**

- `src/gmldf/automl/regression.py`
- `tests/unit/automl/test_regression_protocol.py`
- `SPEC-automl.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** Explicit finite numeric random-holdout protocol, mean/Ridge variants and only-listed versioned domains integrated through the shared supervised owned-worker budget, validation-only search, untouched target-mutation oracle, MAE/minimize and R2/maximize checks, assessed/default and separate optional full-data artifacts.23protocol/9nativecandidate/5training/8trustedlifecycle and4public pandas/Polars-transfer recipe checks verify the path. No-fit reload/inference and root/pickle permission verified.1256native integrated checks pass in264.47s (1external portability case deselected); independent standard-pip sklearn-only profile passes19related checks (2Polars cases deselected for that profile). Build/lint/format/diff pass. New unconnected clustering protocol checks prepared after that integrated snapshot are not part of its count; public clustering is still pending. No separate review.

<a id="t050"></a>

### [x] T050: Fit scikit-learn regression candidates

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Explicitly listed baseline/estimator tune through the shared trial budget and validation ranking. Its default search domains are registered and overridable.
- [x] A synthetic oracle verifies selection remains unchanged when test targets change.
- [x] Complete generic regression train/save/load/infer passes a synthetic end-to-end example within declared tolerance.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_sklearn_regression.py tests/e2e/test_regression.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T049, T047, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/sklearn_regression.py`
- `tests/contract/automl/test_sklearn_regression.py`
- `tests/e2e/test_regression.py`
- `examples/regression/workflow.yaml`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (5 files).

**Evidence (2026-11-19):** Explicit finite numeric random-holdout protocol, mean/Ridge variants and only-listed versioned domains integrated through the shared supervised owned-worker budget, validation-only search, untouched target-mutation oracle, MAE/minimize and R2/maximize checks, assessed/default and separate optional full-data artifacts.23protocol/9nativecandidate/5training/8trustedlifecycle and4public pandas/Polars-transfer recipe checks verify the path. No-fit reload/inference and root/pickle permission verified.1256native integrated checks pass in264.47s (1external portability case deselected); independent standard-pip sklearn-only profile passes19related checks (2Polars cases deselected for that profile). Build/lint/format/diff pass. New unconnected clustering protocol checks prepared after that integrated snapshot are not part of its count; public clustering is still pending. No separate review.

<a id="t051"></a>

### [x] T051: Implement explicit clustering assessment

**Description:** Provide task-appropriate first-release clustering evaluation without a supervised-metric assumption.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Require explicit clustering task/candidates/metric and a valid internal or external-label assessment protocol.
- [x] Reject degenerate cluster counts, insufficient data, invalid/non-finite scores, and supervised-only metrics without labels.
- [x] Clustering evidence describes its assessment limits without pretending it has forecasting/classification accuracy.

**Verification:**

```sh
python3 -m pytest tests/unit/automl/test_clustering_protocol.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Record supported candidate/assessment limitations; users explicitly configure the task, algorithm list, and valid metric.

**Dependencies:** T038, T017

**Files likely touched:**

- `src/gmldf/automl/clustering.py`
- `tests/unit/automl/test_clustering_protocol.py`
- `SPEC-automl.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-19):** 22missing-protocolRED cases preceded explicit bounded internal/external clustering holdouts and real sklearn metrics.24protocol checks plus63connected clustering/classification/regression protocol cases pass. Unique nonnull row identity, disjoint cohorts/assessment bounds, no row-ID/ground-truth feature leakage, all4supported metrics, invalid/degenerate/nonfinite rejection and sparse unsupported-pair rejection without densification verified. Limits/score-population semantics and concrete candidate choice recorded in SPEC-automl.md. Build/lint/format/diff pass. This protocol does not advertise public KMeans fitting/inference yet; that is T052. Last integrated1256snapshot predates this new unconnected protocol. No review.

### Checkpoint C18: After T049, T050, T051

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 19: T052, T053, T054

<a id="t052"></a>

### [x] T052: Fit a clustering candidate

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] The explicitly configured clustering estimator uses shared budgets/failures and returns cluster assignments plus assessment evidence. Its default search domains are registered and overridable.
- [x] A generic clustering end-to-end example preserves row identity and preprocessing across save/load and supported prediction.
- [x] Predict-unsupported algorithms declare that limitation before an inference run.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_clustering.py tests/e2e/test_clustering_recipe.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T051, T047, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/sklearn_clustering.py`
- `tests/contract/automl/test_clustering.py`
- `tests/e2e/test_clustering_recipe.py`
- `examples/clustering/workflow.yaml`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (5 files).

**Evidence (2026-11-19):** Explicit native KMeans/versioned domains, fold-fitted preprocessing, bounded task-specific workers/events/selection, internal/external population evidence, default evaluated model and separate full-data refit, immutable trusted loading, ml.assignments and row-ID-preserving no-fit prediction implemented.13nativecandidate/7coordinator/6trustedlifecycle/5alias/5population contracts and4public pandas/Polars-transfer recipes verify the relevant boundaries.1320native integrated checks pass in295.41s (1external portability case deselected;1upstream physical-core-discovery warning), and21related checks pass in an independent standard-pip sklearn-only environment (2Polars cases deselected for that profile). Unknown/predict-unsupported algorithms reject before fitting/inference access. Build/lint/format/diff pass. Initial two-output fixture aliases were replaced with separate option mappings; pytest basename collision fixed by naming the e2e test test_clustering_recipe.py and updating this plan/spec commands, preserving every assertion. Separate review remains deferred.

<a id="t053"></a>

### [x] T053: Add XGBoost candidates

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Explicitly supported classification/regression variants validate parameters and reuse task-specific evaluation. Its default search domains are registered and overridable.
- [x] CPU example fits obey budgets/cancellation and serialize/reload without preprocessing drift.
- [x] Spark-distributed/GPU variants remain unsupported until separately verified; optional dependency isolation holds.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_xgboost.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T050, T047, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/xgboost.py`
- `tests/contract/automl/test_xgboost.py`
- `pyproject.toml`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** Native CPU XGBoost3.2.0 classification/regression uses explicit v1 domains and the shared bounded supervised runner. Twenty-one candidate/search checks,14 trusted lifecycle checks,4 public Python/CLI recipe checks and package isolation pass (40 in the independent standard-pip xgboost profile; `pip check` clean). Integrated native suite:1359 passed,1 external portability test deselected,1 upstream loky warning. Ruff/format/build pass. Only listed algorithms run; cancellation retains known evidence without artifacts; evaluated/refit artifacts remain distinct. Native loading checks dependency/CPU/seed/parameter/preprocessing/class identity and never fits. The tested macOS profile needs its own command-scoped OpenMP path; Linux CPU-only dependency selection is implemented but Linux runtime evidence is not claimed. GPU/Spark-distributed/active multi-rank modes reject.

<a id="t054"></a>

### [x] T054: Add Prophet forecasting

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Prophet forecasts from the declared origin/horizon using validated parameters and explicit date/target mapping. Its default search domains are registered and overridable.
- [x] Validation/test isolation, cancellation, failed fits, and reload predictions pass the shared forecasting contract.
- [x] Unsupported seasonality/exogenous/grouped settings fail rather than being ignored.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_prophet.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T019, T022, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/prophet.py`
- `tests/contract/automl/test_prophet.py`
- `pyproject.toml`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** Prophet1.5.0/CmdStanPy1.3.2 native Stan fits and explicit v1 domains use the shared bounded temporal search/assessment/refit runner. Native JSON preserves UTC microsecond time fields; loading validates parameters/seed/history/lattice/dependencies and never fits or unpickles. Twenty-eight focused checks cover native/error/constant-target/seasonality behavior, validation/test isolation, cancellation, failed trials and trusted inconsistent-state rejection;2 public Python/CLI recipes verify evaluated and separate refit origins. Independent standard-pip Prophet-only profile:31 checks and clean `pip check`, without sklearn/Arrow/Spark. Connected regressions:402 passed. Integrated native suite:1389 passed,1 external portability check deselected,26 visible upstream warnings (loky/Prophet pandas). Build/Ruff/format pass. Unsupported custom/automatic seasonality, capacity/exogenous/grouped/MCMC modes reject. Only CPython3.11.18/macOS arm64 native runtime is claimed.

### Checkpoint C19: After T052, T053, T054

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 20: T055, T056, T057

<a id="t055"></a>

### [x] T055: Add PySpark ML candidates

**Description:** Expand the candidate list only when needed; no adapter stubs for untested models.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] One approved classifier and regressor fit through native Spark pipelines without driver dataframe collection. Its default search domains are registered and overridable.
- [x] Real Spark tests verify split/preprocessing isolation, metric direction, artifact reload, and resource/cancellation semantics.
- [x] Record only tested Spark/runtime/candidate combinations; unsupported cancellation modes are rejected.

**Verification:**

```sh
python3 -m pytest tests/integration/automl/test_spark_ml.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T044, T050, T047, T086

**Files likely touched:**

- `src/gmldf/automl/candidates/spark_ml.py`
- `tests/integration/automl/test_spark_ml.py`
- `docs/compatibility.md`
- `src/gmldf/automl/default_spaces.py`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-19):** Native PySpark4.3.0 multinomial logistic/normal linear pipelines, explicit v1 domains, training-only imputation/scaling/indexing/encoding and distributed prediction/metrics are implemented. Exact stable-id holdouts remain disjoint across repartitioning; changed test targets cannot alter validation ranking. The shared budget scopes native phases to owned local job groups; real checks prove deadlines/cancellation, caller property restoration and concurrent caller-job preservation. Immutable native pipeline bundles validate bounded paths/classes/versions, fitted signatures/parameters/populations and reload without fitting. Default evaluated/separate full-data-refit report semantics match core contracts. Combined explicit integration checks:76 passed (61 Spark checks plus15 existing owned-worker checks). Independent standard-pip Spark-ML-only profile:46 passed with clean `pip check`, no pandas/Arrow/sklearn/SciPy. Full native suite:1415 passed,1 external portability check deselected,26 visible upstream warnings. Ruff/format/build pass; no type checker configured. Tested runtime:CPython3.11.18/macOS arm64, PySpark4.3.0/Py4J0.10.9.9/NumPy2.4.6, Temurin21.0.13.1+2. Remote/local-cluster/Connect budget modes and direct deadline/cancellable loading reject until verified; public Spark CSV/runtime binding remains separate work.

<a id="t056"></a>

### [x] T056: Support group-aware and temporal CV

**Description:** Deliver this automl capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-automl.md](../SPEC-automl.md)

**Acceptance criteria:**

- [x] Group-aware and temporal protocols prevent entity/time leakage with explicit gap/cutoff semantics.
- [x] Preprocessing is fitted per fold; fold scores, total candidate trials, fold fits, and final refits are accounted separately.
- [x] Test data never enters folds or tuning; invalid groups/time/fold cardinalities fail early.

**Verification:**

```sh
python3 -m pytest tests/contract/automl/test_group_time_cv.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T048, T050

**Files likely touched:**

- `src/gmldf/automl/splits.py`
- `src/gmldf/automl/search.py`
- `tests/contract/automl/test_group_time_cv.py`
- `docs/evaluation.md`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-26):** 30 CV contract cases cover group/timestamp isolation,
explicit gaps, early invalid cohorts, fold-local imputation/scaling, test-target
mutation, distinct evaluated/refit trusted reload, cancellation and failed folds,
and CPU XGBoost temporal artifacts. Two public Python/CLI CV cases pass. Seven
core fold-evidence checks pass. Integrated native suite:1454 passed,1 external
portability check deselected,26 existing upstream warnings (866.27s).
Isolated sklearn wheel profile:28 passed,2 XGBoost cases excluded by explicit
profile selection; dependency check clean, no unrelated backend packages.
Ruff/format/build/diff checks pass. Separate review remains deferred.

<a id="t057"></a>

### [x] T057: Track model comparisons in MLflow

**Description:** Deliver this model-lifecycle capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-model-lifecycle.md](../SPEC-model-lifecycle.md)

**Acceptance criteria:**

- [x] A real isolated tracking server receives parent/trial runs, parameters, metric direction, outcomes, and artifacts.
- [x] Required tracking outage fails the run; explicitly best-effort tracking records degraded status.
- [x] The example/base install still needs no MLflow server or import; credentials stay redacted.

**Verification:**

```sh
python3 -m pytest tests/integration/model_lifecycle/test_mlflow_tracking.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T026, T024

**Files likely touched:**

- `src/gmldf/model_lifecycle/mlflow_tracking.py`
- `tests/integration/model_lifecycle/test_mlflow_tracking.py`
- `pyproject.toml`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-26):** MLflow3.18.0 skinny client and separate real localhost
server pass7 integration checks: parent/trial records, parameters/metric direction,
metadata artifacts, redaction, required/best-effort public workflow outages and an
actual stalled HTTP deadline. Independent standard-pip client/server dependency
checks are clean. At this checkpoint the full server could not share the then-dateutil4 sklearn
profile (Graphene requires<3). The later T060 compatibility correction pins
2.9.0.post0/six1.17.0 and removes that co-install conflict; separate server/client
environments remain the integration setup.
384 connected core/workflow/offline checks and22 unselected-tracking public/base
checks pass. Build/Ruff/format/diff checks pass. Native bundles remain local;
explicit registry operations are T058. Review remains deferred.

### Checkpoint C20: After T055, T056, T057

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 21: T058, T059, T060

<a id="t058"></a>

### [x] T058: Pin registry aliases to immutable models

**Description:** Deliver this model-lifecycle capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-model-lifecycle.md](../SPEC-model-lifecycle.md)

**Acceptance criteria:**

- [x] Configured aliases resolve once at run start to immutable versions recorded in provenance.
- [x] Concurrent alias changes do not change an in-progress inference model; corrupt/missing/untrusted versions fail safely.
- [x] Registration is explicit and cannot automatically promote a champion or deploy a service.

**Verification:**

```sh
python3 -m pytest tests/integration/model_lifecycle/test_mlflow_registry.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T057, T023

**Files likely touched:**

- `src/gmldf/model_lifecycle/mlflow_registry.py`
- `tests/integration/model_lifecycle/test_mlflow_registry.py`
- `docs/model-registry.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-26):** Eight real MLflow3.18.0 registry checks cover explicit
registration without alias changes, immutable resolve/load across alias changes,
corrupt remote bytes, missing/untrusted versions/cache, separate registration
permission, size limits, Python inference with an alias change between resolution
and loading, and CLI provenance. Seven tracking regressions remain green.
392 connected core/workflow/config checks,2 resolution-provenance checks,
96 local loader/base regressions and23 offline/base checks in an environment
without MLflow pass. A separate real kernel file-limit test proves changed-content
downloads remain bounded and the worker limit is restored. Build/Ruff/format/diff
checks pass. The exact verified profile and unsupported engine combinations are
recorded in docs/model-registry.md; separate review is deferred.

<a id="t059"></a>

### [x] T059: Define object-store transfer semantics

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] Object sources/sinks separate format from storage provider and preserve schema/content identity/version where available.
- [x] Limits, staging/publish semantics, credential resolution, partial failures, and retry safety are explicit.
- [x] Shared contract cases cover stale versions, missing objects, denied access, interrupted uploads, and changed-content retries.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_object_store.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T013, T006

**Files likely touched:**

- `src/gmldf/data_io/object_store.py`
- `tests/contract/data_io/test_object_store.py`
- `docs/connectors/object-storage.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-26):** 37 storage-contract cases pass for explicit format and
native identity, version/ETag pinning, missing/denied access, byte bounds, corrupt
and interrupted reads, atomic creates, conditional overwrite, changed-content
retries, known/unknown/invalid commit evidence, private credential resolution and
cooperative cleanup. All136 existing/new data-I/O checks pass; build/Ruff/format
and diff checks pass. These are storage primitives with codec/backend obligations,
not verified cloud providers. Concrete format adapters and real SDK/service gates
remain T060–T062. Separate review remains deferred.

<a id="t060"></a>

### [ ] T060: Read and publish S3 datasets

**Description:** Use provider identity/secret references; do not claim atomic rename or exactly-once behavior absent a provider guarantee.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] CSV/Parquet S3 access uses the shared source/sink contract with explicit identity/version and bounded materialization.
- [ ] Default writes preserve existing destinations; overwrite/append capabilities and non-atomic/ambiguous failures are accurately declared.
- [ ] An isolated live round trip and auth/version/failure cases pass before the exact provider/engine profile is verified.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_s3.py -q
python3 -m pytest tests/integration/data_io/test_s3.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: requires approved test credentials/storage; contract tests alone do not complete this task.

**Dependencies:** T059, T013

**Files likely touched:**

- `src/gmldf/data_io/s3.py`
- `tests/contract/data_io/test_s3.py`
- `tests/integration/data_io/test_s3.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Coding evidence (2026-11-26):** Native Boto3/HTTP request contracts, bounded CSV/Parquet codec composition, offline identity/connection validation, pandas provider selection, pinned `s3` extra and opt-in live harness implemented. All177 local I/O contracts pass; two live cases collect but were not executed because no approved AWS test prefix/identity exists. Public capability status remains planned; real round-trip and denied-identity evidence is still required. See docs/connectors/s3.md. No cloud resource access or provisioning performed.

### Checkpoint C21: After T058, T059, T060

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 22: T061, T062, T063

<a id="t061"></a>

### [ ] T061: Read and publish ADLS datasets

**Description:** Use provider identity/secret references; do not claim atomic rename or exactly-once behavior absent a provider guarantee.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] CSV/Parquet ADLS access uses the shared source/sink contract with explicit identity/version and bounded materialization.
- [ ] Default writes preserve existing destinations; overwrite/append capabilities and non-atomic/ambiguous failures are accurately declared.
- [ ] An isolated live round trip and auth/version/failure cases pass before the exact provider/engine profile is verified.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_adls.py -q
python3 -m pytest tests/integration/data_io/test_adls.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: requires approved test credentials/storage; contract tests alone do not complete this task.

**Dependencies:** T059, T013

**Files likely touched:**

- `src/gmldf/data_io/adls.py`
- `tests/contract/data_io/test_adls.py`
- `tests/integration/data_io/test_adls.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Coding evidence (2026-11-27):** ADLS Gen2 Blob-interoperability store, ETag-pinned finite-range reads, single conditional BlockBlob PUTs, offline account/identity validation, pandas providers, pinned extra and opt-in live harness implemented.23 native SDK/HTTP contracts pass;86 applicable checks pass in a clean standard-pip `gmldf[adls]` environment and215 I/O contracts pass. Both environments have compatible dependency sets. Two live cases collect but remain unexecuted without approved Azure storage/identity; task and capability status stay incomplete/planned. See docs/connectors/adls.md.

<a id="t062"></a>

### [ ] T062: Read and publish Google Cloud Storage datasets

**Description:** Use provider identity/secret references; do not claim atomic rename or exactly-once behavior absent a provider guarantee.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] CSV/Parquet Google Cloud Storage access uses the shared source/sink contract with explicit identity/version and bounded materialization.
- [ ] Default writes preserve existing destinations; overwrite/append capabilities and non-atomic/ambiguous failures are accurately declared.
- [ ] An isolated live round trip and auth/version/failure cases pass before the exact provider/engine profile is verified.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_gcs.py -q
python3 -m pytest tests/integration/data_io/test_gcs.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: requires approved test credentials/storage; contract tests alone do not complete this task.

**Dependencies:** T059, T013

**Files likely touched:**

- `src/gmldf/data_io/gcs.py`
- `tests/contract/data_io/test_gcs.py`
- `tests/integration/data_io/test_gcs.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Coding evidence (2026-11-27):** Generation-pinned GCS store, CRC32C-protected conditional single-request upload, bounded range reads, workload identity validation, public-provider dispatch, pinned extra and opt-in live harness implemented.15 native SDK/HTTP checks and78 clean-profile checks pass;230 I/O contracts pass. Standard-pip `gmldf[gcs]` installs cleanly. This SDK starts background bucket metadata requests; the profile requires the documented operator opt-out and never mutates global settings. Two live cases collect but cannot run without approved GCP project/storage/identity. Capability and task remain planned/incomplete. See docs/connectors/gcs.md.

<a id="t063"></a>

### [x] T063: Define transactional database I/O contracts

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] SQL value parameters and driver-specific validated/quoted identifiers are distinct from arbitrary executable config.
- [x] Transactions, snapshot limits, append/overwrite/upsert capabilities, and commit/retry receipts are explicit.
- [x] Unknown commit results or reused write keys with changed payload cannot cause a blind repeated append.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_sql_contract.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T013, T006

**Files likely touched:**

- `src/gmldf/data_io/sql.py`
- `tests/contract/data_io/test_sql_contract.py`
- `docs/connectors/sql.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-11-26):** Shared strict identifier/value binding, explicit bounded snapshot contracts and durable transactional write identity implemented. Fifteen focused contracts pass, including real SQLite commit/rollback and ledger reconciliation after a lost acknowledgement;332 I/O/core/install regressions pass. Ruff/format/build pass. No enterprise driver, live database profile or automatic retry is certified. See docs/connectors/sql.md.

### Checkpoint C22: After T061, T062, T063

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 23: T064, T065, T066

<a id="t064"></a>

### [ ] T064: Read SQL Server tables and queries

**Description:** Confirm target database versions and driver requirements before choosing compatibility pins.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] An approved SQL Server version/driver/auth profile reads typed tables or parameterized queries with encrypted transport.
- [ ] Identifiers/parameters, empty results, Unicode/decimal/timestamps, row/byte bounds, and auth/schema errors pass contract cases.
- [ ] Live evidence records snapshot guarantees or reproducibility limits without credentials.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_sqlserver_read.py -q
python3 -m pytest tests/integration/data_io/test_sqlserver_read.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: approved isolated database and credentials; no schema migration in a shared database.

**Dependencies:** T063

**Files likely touched:**

- `src/gmldf/data_io/sqlserver.py`
- `tests/contract/data_io/test_sqlserver_read.py`
- `tests/integration/data_io/test_sqlserver_read.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**Coding evidence (2026-11-27):** Planned pandas/ODBC table reader, strict connection/identity binding, mandatory TLS certificate settings, bounded parameterized equality queries, typed native/empty frames, cooperative fetch cancellation and cleanup implemented.14 local DB-API/factory contracts pass;251 combined I/O/enterprise checks pass. Candidate pyodbc5.5.0 wheel installs, but its native ODBC runtime is unavailable and the user confirms no test SQL Server/Oracle databases. One opt-in read-only live case collects but is unexecuted. No SQL Server/ODBC version is certified; public status stays planned. Raw SQL and writes remain separate unfinished scope. See docs/connectors/sqlserver.md.

<a id="t065"></a>

### [ ] T065: Write SQL Server results safely

**Description:** Only implement modes requested for the confirmed provider; no generic upsert syntax is assumed.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Default nonreplacement and explicit supported write modes preserve schema and destination boundaries.
- [ ] Transaction rollback, ambiguous commit, duplicate write identity, and changed payload return truthful receipts without unsafe retries.
- [ ] Real isolated database tests verify advertised append/overwrite/upsert modes; unsupported modes reject during preflight.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_sqlserver_write.py -q
python3 -m pytest tests/integration/data_io/test_sqlserver_write.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: destructive cases restricted to explicitly isolated test tables.

**Dependencies:** T064, T063

**Files likely touched:**

- `src/gmldf/data_io/sqlserver.py`
- `tests/contract/data_io/test_sqlserver_write.py`
- `tests/integration/data_io/test_sqlserver_write.py`

**Estimated scope:** Medium (3 files).

**Coding evidence (2026-11-27):** Planned new-table-only writer and dispatch implemented using a separately approved durable ledger, unique-key serializable reservation, bound DDL/data statements, exact decimal precision/scale and timestamp/nullability checks, bounded materialization, and truthful precommit/unknown/postcommit cleanup receipts.20 focused contracts pass, including unsafe modes and changed/pending identity rejection; shared transaction semantics have real SQLite rollback/reconciliation evidence. One opt-in SQL Server real-commit acknowledgement/reconciliation harness collects but is unexecuted because no native ODBC runtime or approved database exists. Append/overwrite/upsert are explicitly unsupported in this first profile; no SQL Server transactional-DDL/locking support is certified. T065 remains incomplete/planned. See docs/connectors/sqlserver.md.

<a id="t066"></a>

### [ ] T066: Read Oracle tables and queries

**Description:** Confirm target database versions and driver requirements before choosing compatibility pins.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] An approved Oracle version/driver/auth profile reads typed tables or parameterized queries with encrypted transport.
- [ ] Identifiers/parameters, empty results, Unicode/decimal/timestamps, row/byte bounds, and auth/schema errors pass contract cases.
- [ ] Live evidence records snapshot guarantees or reproducibility limits without credentials.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_oracle_read.py -q
python3 -m pytest tests/integration/data_io/test_oracle_read.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: approved isolated database and credentials; no schema migration in a shared database.

**Dependencies:** T063

**Files likely touched:**

- `src/gmldf/data_io/oracle.py`
- `tests/contract/data_io/test_oracle_read.py`
- `tests/integration/data_io/test_oracle_read.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

### Checkpoint C23: After T064, T065, T066

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 24: T067, T068, T069

**Coding evidence (2026-11-27):** Planned Oracle Thin TCPS table reader and dispatch, per-query exact NUMBER fetching, lossless int/date conversion guards, typed metadata checks, bounded arrays/fetching, read-only transactions and cleanup implemented.13 SDK/local contracts and31 applicable checks in a clean standard-pip Oracle-only environment pass;284 combined I/O/enterprise checks pass. An initial extra CSV/Arrow selection required PyArrow absent from this minimal profile; corrected profile selection keeps all assertions and leaves Arrow checks in the full development environment. One read-only live case collects but remains unexecuted: user confirms no Oracle test database. Candidate bindings/installation are not server/auth/TLS certification; public task/status remain incomplete/planned. See docs/connectors/oracle.md.

<a id="t067"></a>

### [ ] T067: Write Oracle results safely

**Description:** Only implement modes requested for the confirmed provider; no generic upsert syntax is assumed.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Default nonreplacement and explicit supported write modes preserve schema and destination boundaries.
- [ ] Transaction rollback, ambiguous commit, duplicate write identity, and changed payload return truthful receipts without unsafe retries.
- [ ] Real isolated database tests verify advertised append/overwrite/upsert modes; unsupported modes reject during preflight.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_oracle_write.py -q
python3 -m pytest tests/integration/data_io/test_oracle_write.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: destructive cases restricted to explicitly isolated test tables.

**Dependencies:** T066, T063

**Files likely touched:**

- `src/gmldf/data_io/oracle.py`
- `tests/contract/data_io/test_oracle_write.py`
- `tests/integration/data_io/test_oracle_write.py`

**Estimated scope:** Medium (3 files).

**Coding evidence (2026-11-27):** Planned append-only Oracle writer/dispatch implemented for preexisting approved tables and durable ledgers, with serializable unique-key reservation, exact schema/precision/native-bind validation, empty-string and generated/default-on-null guards, bounded row preparation and truthful receipts.11 local contracts and45 applicable checks in the clean Oracle environment pass;298 combined I/O/enterprise checks pass. Shared SQL rollback now preserves typed safe errors, covered by3 real SQLite regressions. An opt-in DML-only real-commit acknowledgement/reconciliation harness collects but was not executed: no Oracle test database exists. Default creation/overwrite/upsert reject before access; there is no transactional-DDL claim. Task and public capability remain incomplete/planned pending live evidence. See docs/connectors/oracle.md.

<a id="t068"></a>

### [ ] T068: Read and write Databricks catalog tables

**Description:** Connector support does not establish Databricks runtime/container support.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Approved catalog/table access uses explicit connection/identity and runtime context rather than notebook globals.
- [ ] Native Spark table paths and any approved external access path are distinguished; no silent driver extraction.
- [ ] Read/write schema, permissions, snapshot provenance, write receipts, and incomplete commits pass real account tests before verification.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_databricks.py -q
python3 -m pytest tests/integration/data_io/test_databricks.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: confirmed workspace/runtime and isolated test catalog.

**Dependencies:** T044, T063, T002

**Files likely touched:**

- `src/gmldf/data_io/databricks.py`
- `tests/contract/data_io/test_databricks.py`
- `tests/integration/data_io/test_databricks.py`
- `docs/connectors/databricks.md`

**Estimated scope:** Medium (4 files).

<a id="t069"></a>

**Coding checkpoint (2026-11-27):** T068 external SQL version-pinned reads and
caller-owned native Spark reads/create-only Delta writes are implemented. Fifteen
local contracts pass; all 308 I/O/install contracts pass. Public provider selection
is wired, with planned capability guards retained. The external pip extra builds
and installs in a clean environment; eight applicable connector cases pass.
Native commit receipts survive JSON and distinguish lost acknowledgement from
acknowledged-write metadata failures. External read/denied-identity integration
tests collect (2) but are not executed without an approved warehouse/table and
identity. Native workspace/write/permission/runtime evidence remains unavailable;
T068 stays unchecked. External writes and native append/overwrite/upsert reject.

### [ ] T069: Read bounded Snowflake datasets

**Description:** Connecting to data externally is not evidence that work executed in a warehouse.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Approved connector/account/auth profile reads validated tables or parameterized queries with explicit result bounds.
- [ ] Source version/snapshot limitations, type fidelity, permission failures, and materialization are recorded.
- [ ] Real account tests exercise schema/Unicode/decimal/timestamp/empty-result cases; no native execution claim follows from reading.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_snowflake_read.py -q
python3 -m pytest tests/integration/data_io/test_snowflake_read.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: isolated Snowflake test data and approved compute/credentials.

**Dependencies:** T063, T002

**Files likely touched:**

- `src/gmldf/data_io/snowflake.py`
- `tests/contract/data_io/test_snowflake_read.py`
- `tests/integration/data_io/test_snowflake_read.py`
- `pyproject.toml`

**Estimated scope:** Medium (4 files).

**T069 coding checkpoint (2026-11-27):** External OAuth table reads use native
qmark bindings, finite SDK 5.2 timeout budgets/no HTTP retry, explicit typed
metadata, bounded pandas construction and statement query-ID provenance. Ten local
contracts pass, including actual installed SDK configuration validation. The new
pip extra passes32 applicable checks in a clean profile. GCS and Snowflake coinstall
with protobuf6.33.6;47 applicable checks and pip check pass in that isolated profile.
Two opt-in account tests collect; live Unicode/decimal/time/empty/denied-identity
evidence is unavailable. Public status remains planned and T069 stays unchecked.
An initial isolated test used a stale same-version wheel; force reinstalling the
explicit new wheel resolved the missing provider without changing tests.

### Checkpoint C24: After T067, T068, T069

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 25: T070, T071, T072

<a id="t070"></a>

### [ ] T070: Write Snowflake result tables

**Description:** Only scoped test tables may be mutated.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Supported table-write modes validate identifiers/schema and return transaction/commit/retry receipts.
- [ ] Default existing-table protection, explicit overwrite/upsert keys, and partial/ambiguous commits pass real tests.
- [ ] Replay behavior cannot duplicate an append after uncertain success; unsupported modes reject before mutation.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_snowflake_write.py -q
python3 -m pytest tests/integration/data_io/test_snowflake_write.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Environment gate: approved isolated destination and warehouse usage.

**Dependencies:** T069, T063

**Files likely touched:**

- `src/gmldf/data_io/snowflake.py`
- `tests/contract/data_io/test_snowflake_write.py`
- `tests/integration/data_io/test_snowflake_write.py`

**Estimated scope:** Medium (3 files).

**T070 coding checkpoint (2026-11-27):** Bounded create-only Snowflake CTAS
publication uses one native-parameter statement, exact decimal/nullability guards,
no executemany/staging and truthful query-ID/metrics/ambiguous receipts. Nine
focused cases and327 I/O contracts pass;42 applicable checks pass against a newly
built wheel in the isolated Snowflake profile. Build/Ruff/format pass. Opt-in
real CTAS/lost-ack/existing-table/readback/cleanup harness collects (1) but no
account is available. Append/overwrite/upsert reject before client access; no
unsafe append replay is implemented. Public status remains planned; T070 unchecked.

<a id="t071"></a>

### [x] T071: Read and publish Delta tables

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] Delta reads record table version/schema and supported writes return a commit/version receipt.
- [x] Default protection plus explicit append/overwrite pass real pinned Spark/Delta tests.
- [x] Non-Delta engines reject Delta output unless a separately verified compatible provider exists.

**Verification:**

```sh
python3 -m pytest tests/integration/data_io/test_delta_batch.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T044, T009

**Files likely touched:**

- `src/gmldf/data_io/delta.py`
- `tests/integration/data_io/test_delta_batch.py`
- `pyproject.toml`
- `requirements/spark.txt`

**Estimated scope:** Medium (4 files).

<a id="t072"></a>

### [x] T072: Merge Delta results with declared keys

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [x] Upsert requires valid keys and an explicit duplicate-key policy; null/duplicate cases are tested.
- [x] Repeated logical writes and changed-payload replays obey the declared transaction/idempotency contract.
- [x] Injected merge failures expose commit state without claiming cross-table atomicity or streaming support.

**Verification:**

```sh
python3 -m pytest tests/integration/data_io/test_delta_upsert.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T071, T063

**Files likely touched:**

- `src/gmldf/data_io/delta.py`
- `tests/integration/data_io/test_delta_upsert.py`
- `docs/connectors/delta.md`

**Estimated scope:** Medium (3 files).

### Checkpoint C25: After T070, T071, T072

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 26: T073, T074, T075

**T071/T072 coding checkpoint (2026-11-30):** Local POSIX Spark4.2.0/Delta4.4.1
read/create/append/overwrite/keyed merge and transaction-history reconciliation
implemented. Twenty-one built-wheel checks pass in the isolated pip profile,
including13 real JVM/table cases and7 offline option/path guards. Source/target
null/duplicate keys, key named count, exact/changed-payload replay, native types,
row overflow and acknowledgements lost after real commits are covered. No hard
process-kill or multi-machine evidence is claimed. The previous temporary JDK
lost files; the same official Temurin21.0.13.1+2 archive was SHA-verified and
restored separately; native tests pass with it. Public Delta data/IO and a separate Spark4.2 processing profile now pass25
installed-wheel checks including14 actual JVM/table cases (all eight public
processing operations). A strict native-nullability bug was reproduced and fixed
in Delta/Databricks writers: stronger physical non-nullability is accepted, while
the unsafe inverse still rejects. The full native integrated suite passes1746 tests (1 external gate deselected,26
upstream warnings); T071/T072 are complete for the documented local profile.

<a id="t073"></a>

### [ ] T073: Install the library in a Databricks host

**Description:** Document and verify installing compatible extras into an existing supported Databricks Python environment; no job orchestration adapter.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [ ] The library and selected extras install in a recorded compatible Databricks runtime/environment.
- [ ] An existing Spark/session context is passed explicitly; imports use no notebook-only globals.
- [ ] Base/optional import behavior and safe missing/incompatible-backend errors are demonstrated without job-management calls.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_databricks_install.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Requires an existing authorized Databricks host; no job creation or custom-container publishing is included.

**Dependencies:** T030, T068, T002

**Files likely touched:**

- `examples/environments/databricks/install.py`
- `tests/integration/execution/test_databricks_install.py`
- `docs/evidence/databricks-install.md`

**Estimated scope:** Medium (3 files).

<a id="t074"></a>

### [ ] T074: Verify current-host Databricks execution

**Description:** Call Python/CLI inside the existing host and verify library compatibility, not platform launch control.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [ ] Data-only and a compatible explicitly configured ML example execute through the normal public API in the existing Databricks host.
- [ ] Output/artifact/provenance/session ownership behavior passes real host checks.
- [ ] Unsupported engine/model/compute combinations reject explicitly; the library issues no remote submit/status/cancel requests.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_databricks_invocation.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** An existing authorized runtime is required; test evidence covers only the actual host profile.

**Dependencies:** T073, T055

**Files likely touched:**

- `examples/environments/databricks/run.py`
- `tests/integration/execution/test_databricks_invocation.py`
- `docs/evidence/databricks-invocation.md`

**Estimated scope:** Medium (3 files).

**T073/T074 coding checkpoint (2026-11-30):** Explicit installation probe,
caller-owned session invocation example and offline-valid native data/train
configs implemented. Five local contracts pass; three real-host gates collect.
Probe reports installation-only scope and retains planned connector status.
No notebook global, package/session replacement or remote job control is used.
Host integration/installation evidence is unavailable; these tasks stay unchecked.

<a id="t075"></a>

### [ ] T075: Invoke the library inside a Snowflake-supported host

**Description:** Users install/invoke compatible optional dependencies in their own supported Snowflake Python/container environment.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [ ] Installation and public API execution succeed inside a documented existing Snowflake-supported host profile.
- [ ] Configured connector/engine/model behavior and durable artifacts use the supplied identity/context without hidden extraction.
- [ ] The library creates no compute pool/image repository/job/service and performs no remote lifecycle management.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_snowflake_invocation.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Requires an existing authorized compatible host; users/platforms own setup and launch.

**Dependencies:** T030, T070, T002

**Files likely touched:**

- `examples/environments/snowflake/run.py`
- `tests/integration/execution/test_snowflake_invocation.py`
- `docs/evidence/snowflake-invocation.md`

**Estimated scope:** Medium (3 files).

### Checkpoint C26: After T073, T074, T075

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 27: T076, T077, T078

<a id="t076"></a>

### [ ] T076: Guard Snowflake host capability boundaries

**Description:** Verify supported combinations and clear rejections; do not invent a new processing engine or in-warehouse orchestration mode.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [ ] Support evidence distinguishes reading Snowflake data externally from execution inside a particular supported Snowflake host.
- [ ] Requests for incompatible Spark/pandas/Polars/DuckDB/model combinations reject rather than silently moving data or changing engine.
- [ ] Record dependencies, enforced transfer limits, and session ownership; do not promise all engines can run inside a warehouse.

**Verification:**

```sh
python3 -m pytest tests/contract/execution/test_snowflake_capabilities.py -q
python3 -m pytest tests/integration/execution/test_snowflake_capabilities.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Real host evidence is required for claimed combinations; no new native-engine contract is assumed.

**Dependencies:** T075, T002

**Files likely touched:**

- `tests/contract/execution/test_snowflake_capabilities.py`
- `tests/integration/execution/test_snowflake_capabilities.py`
- `docs/compatibility.md`

**Estimated scope:** Medium (3 files).

**T075/T076 coding checkpoint (2026-11-30):** Explicit service-OAuth/native
connection mode binds account/hostname to the existing platform environment before
resolving its token; external mode retains its own identity/endpoint. Bounded
rotating-token resolver, public API example, offline-valid pandas data/train
templates and host/boundary gates implemented. Thirty-one connected local checks
pass (23 SQL provider/8 host checks);46 installed-wheel Snowflake-profile checks
pass. Five real-host gates collect but are not executed. No Snowpark extraction,
engine fallback, compute/service creation or lifecycle management is added.
Actual service/container installation and live account evidence are unavailable;
T075/T076 remain unchecked. The separate C25 group checkpoint remains unchecked
because T070 live evidence and the review milestone are still outstanding.

<a id="t077"></a>

### [ ] T077: Verify user-managed AWS-hosted invocation

**Description:** Exercise the same library API in an existing AWS-hosted Python/container environment; no EKS/ECS/Batch/SageMaker control-plane adapter.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [ ] An existing user-managed AWS host installs compatible extras and runs configured data/ML paths through Python or CLI.
- [ ] Host identity and S3 artifacts work without embedded credentials; outputs persist and runtime identity is recorded.
- [ ] The library makes no infrastructure/job-management requests, and evidence identifies only the tested host/profile.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_aws_host.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** An existing authorized AWS test host is needed; no new orchestration target or cluster is selected.

**Dependencies:** T030, T060, T002

**Files likely touched:**

- `examples/environments/aws/run.py`
- `tests/integration/execution/test_aws_host.py`
- `docs/evidence/aws-host.md`

**Estimated scope:** Medium (3 files).

**T077 coding checkpoint (2026-11-30):** AWS workload-identity data/train
examples and an explicitly guarded opaque S3 model-bundle publisher implemented.
Twelve local recipe/transport checks pass, including actual SDK PUT shape,
checksum/size/scope guards and truthful unknown/committed cleanup outcomes.
Thirty-five checks and pip check pass in the isolated S3 installed-wheel profile.
The publication iterator yields each receipt before any subsequent copy, without
rewriting native local artifact references. Three real object/host gates collect;
none ran against AWS. No infrastructure/job lifecycle client is added. Existing
host/role/scoped S3 evidence is unavailable; T077 remains unchecked and the new
artifact publication capability stays planned.

<a id="t078"></a>

**Coding evidence (2026-12-01):** Public source-version metadata, secret redaction before downstream receipts, explicit unknown versions, and real local Delta lost-acknowledgement reconciliation implemented. Nine provenance contracts, five installed-wheel native/metadata cases and the integrated 1,785-test suite pass. External provider dependencies remain unverified; this task stays open for those acceptance gates. See docs/evidence/io-guarantees.md.

### [ ] T078: Verify source provenance and commit recovery

**Description:** Deliver this data-io capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-data-io.md](../SPEC-data-io.md)

**Acceptance criteria:**

- [ ] Documented source snapshots/versions are reflected in RunResult; unknown guarantees explicitly limit reproducibility.
- [ ] An advertised idempotent write survives repeated requests and rejects changed-payload identity reuse under injected ambiguous commit.
- [ ] Providers lacking those guarantees explicitly disable retries; no matrix entry gains stronger guarantees than live evidence.

**Verification:**

```sh
python3 -m pytest tests/contract/data_io/test_provenance.py -q
python3 -m pytest tests/integration/data_io/test_commit_recovery.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T062, T065, T067, T068, T070, T072

**Files likely touched:**

- `tests/contract/data_io/test_provenance.py`
- `tests/integration/data_io/test_commit_recovery.py`
- `docs/evidence/io-guarantees.md`

**Estimated scope:** Medium (3 files).

### Checkpoint C27: After T076, T077, T078

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 28: T079, T080, T081

<a id="t079"></a>

### [x] T079: Demonstrate enterprise policy templates

**Description:** Deliver this core-contracts capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-core-contracts.md](../SPEC-core-contracts.md)

**Acceptance criteria:**

- [x] Approved operation/connector/output/runtime restrictions deny work before data access and produce redacted audit evidence.
- [x] A reusable config template works with environment-specific connections without customer code copies.
- [x] Documentation distinguishes these local hooks from IAM, tenancy, SSO, or a hosted governance product.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_enterprise_policy.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T026, T058

**Files likely touched:**

- `examples/enterprise/policy.yaml`
- `examples/enterprise/workflow.yaml`
- `tests/e2e/test_enterprise_policy.py`
- `docs/enterprise.md`

**Estimated scope:** Medium (4 files).

**Evidence (2026-11-27):** Reusable host-owned policy/workflow templates and documentation added. Seven public Python end-to-end checks pass: allowed synthetic data execution, five deny dimensions before business I/O, and environment-specific connection binding denied before secret resolution. Audit evidence uses safe public errors; docs separate local hooks from IAM/SSO/tenancy and describe preflight audit ownership. Existing hooks were reused without new runtime abstractions.

<a id="t080"></a>

### [ ] T080: Optionally assess a user's business dataset (optional)

**Description:** Supplement generic release acceptance with an explicitly supplied business dataset. This optional task is not a single-use-case release gate.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [ ] Record the approved dataset access/snapshot, quality metric/threshold, horizon, and resource budget before running.
- [ ] Evaluate user-listed candidates (including a baseline only if listed) with the declared untouched assessment protocol and report whether the user's actual threshold was met.
- [ ] No threshold is weakened to pass; customer data/credentials are never committed.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_business_acceptance.py -m integration -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Gate:** Optional: requires a user's dataset access, declared metric/quality threshold, and authorized resource scope; absence does not narrow or block generic release acceptance.

**Dependencies:** T033

**Files likely touched:**

- `examples/forecasting/business-acceptance.yaml`
- `tests/e2e/test_business_acceptance.py`
- `docs/evidence/business-acceptance.md`

**Estimated scope:** Medium (3 files).

<a id="t081"></a>

### [ ] T081: Audit the full first-release capability inventory

**Description:** Require all named connectors/engines/tasks/model integrations and output types, each in a verified supported combination.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [ ] Every originally requested connector, four engines, four task families, named ML integrations, and output type has implementation and verified acceptance evidence before release completion.
- [ ] Each claimed combination links actual host/provider/version evidence; unsupported pairs are explicit and cannot hide an entirely missing required capability.
- [ ] Import isolation, bounds, security failures, persistence, and task-specific evaluation requirements have no unexplained spec gaps.

**Verification:**

```sh
python3 -m pytest tests/contract/core/test_capability_evidence.py -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T045, T052, T053, T054, T055, T056, T058, T078, T074, T076, T077, T079, T085, T086, T087, T048, T050, T052

**Files likely touched:**

- `docs/compatibility.md`
- `docs/evidence/capability-acceptance.md`
- `tests/contract/core/test_capability_evidence.py`

**Estimated scope:** Medium (3 files).

### Checkpoint C28: After T079, T080, T081

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Stage 29: T082, T083, T084

<a id="t082"></a>

### [x] T082: Verify optional environment installations

**Description:** Deliver this execution capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-execution.md](../SPEC-execution.md)

**Acceptance criteria:**

- [x] Each claimed environment installs from its pinned resolution independently; dependencies for incompatible backends need not coexist.
- [x] Base/data-only imports avoid unnecessary ML/cloud libraries and missing extras produce useful errors.
- [x] Environment/version/architecture identities match capability evidence; untested profiles cannot become verified.

**Verification:**

```sh
python3 -m pytest tests/integration/execution/test_install_profiles.py -m integration -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T081

**Files likely touched:**

- `tests/integration/execution/test_install_profiles.py`
- `requirements/compatibility-index.json`
- `docs/evidence/install-profiles.md`

**Estimated scope:** Medium (3 files).

**Evidence (2026-12-01):** All21 independent current-wheel offline pip installation gates pass (211.82s), with exact runtime locks, pip check, import isolation and useful base missing-extra rejection. SQL Server explicitly records installed-but-import-blocked because libodbc is absent; cloud/DB/platform runtime capabilities remain planned. T081 formal audit remains deferred and release acceptance is not implied. See docs/evidence/install-profiles.md.

<a id="t083"></a>

### [x] T083: Finish user-facing configuration documentation

**Description:** Deliver this recipes capability through the provider contracts, keeping previously completed paths working.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [x] Documented Python/CLI data/train/infer invocations execute in the current host; no remote submit/status/cancel API is advertised.
- [x] Users can locate examples, input/output schemas, candidate budgets, failure meanings, profiles, and supported combinations.
- [x] BizInsights is acknowledged as selective inspiration without copying its code, customer logic, or mandatory layer conventions.

**Verification:**

```sh
python3 -m pytest tests/e2e/test_documented_commands.py -q
```

- [x] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T082

**Files likely touched:**

- `README.md`
- `docs/configuration.md`
- `docs/quickstart.md`
- `docs/compatibility.md`
- `tests/e2e/test_documented_commands.py`

**Estimated scope:** Medium (5 files).

**Evidence (2026-12-01):** Three documented-command tests pass, covering fresh public Python and CLI data/train/trusted-infer flows with exact outputs, only-listed candidates and immutable model identity. README/config/quickstart/profile/recipe/development links now describe implemented local profiles and unverified external modes accurately; all changed local documentation links resolve. Synthetic examples and selective BizInsights inspiration are explicit. Wheel/sdist build and Ruff checks pass. Formal review remains deferred.

<a id="t084"></a>

### [ ] T084: Review generic first-release acceptance

**Description:** Review the complete requested capability inventory against the confirmed library intent. A forecasting milestone or optional business-data test cannot substitute for generic release readiness.

**Spec:** [SPEC-recipes.md](../SPEC-recipes.md)

**Acceptance criteria:**

- [ ] All eight specs and the confirmed intent trace to completed required capability evidence; each named connector/engine/task/model family has a verified supported combination.
- [ ] Only user-listed algorithms/metric/engine run; default overrides, explicit bounded transfers, evaluated results and optional full-data refit pass end-to-end checks.
- [ ] User review records remaining technical blockers accurately; no package publish, merge, deployment, or remote-job management is performed.

**Verification:**

```sh
python3 -m pytest tests/unit tests/contract tests/e2e -m 'not integration' -q
```

- [ ] Command(s) pass in the selected environment; inspect actual outputs/evidence against the criteria.

**Dependencies:** T083, T033

**Files likely touched:**

- `docs/evidence/final-acceptance.md`
- `tasks/todo.md`
- `tasks/plan.md`

**Estimated scope:** Medium (3 files).

### Checkpoint C29: After T082, T083, T084

- [ ] Required tasks in this group meet their criteria; incomplete live evidence remains visible. Optional work is not counted as a release blocker.
- [ ] Applicable focused/regression tests, build, lint, and formatting pass for implemented environments; no weakening or placeholder support.
- [ ] Review milestone evidence and dependencies before proceeding; intermediate examples do not constitute release completion.


## Final coding verification checkpoint (2026-12-01)

65/86 required tasks meet their recorded acceptance criteria. Remaining:18 tasks awaiting native/live host or service evidence,3 deferred review milestones; optionalT080 is separate. All currently executable coding slices are complete.

Final integrated suite:1,787 passed,1 external integration gate deselected,26 upstream warnings (434.86s). Independent installation gates:21 passed (211.82s), with SQL Server native import explicitly blocked by absent libodbc. Documented public Python/CLI data/train/infer tests:3 passed (8.66s), including the final Python variant tested after full-suite collection. Wheel/sdist build, Ruff lint/format, local documentation links and diff whitespace checks pass. No configured type checker. Docker daemon unavailable and kubectl context unset; real cloud/database/platform acceptance remains unverified. Formal reviews remain deferred by user instruction. No external changes performed.

**Docker follow-up (2026-12-01):** T028 now passes real container acceptance. Required totals:66/86 complete,20 remain (17 external/native acceptance tasks and3 deferred review milestones). Docker Desktop is running; Kubernetes context/service/database gates remain separate.
