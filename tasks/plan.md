# Implementation Plan: Generic Data and Machine Learning Library

Updated: 2026-12-01
Status: implementation in progress; completed tasks and evidence are recorded in the backlog.
Task status source: [todo.md](todo.md).


## Current coding checkpoint

- Completed:66 of86 required tasks;20 required tasks remain, plus optionalT080.
- Coding checkpoint:all remaining independently executable coding slices are implemented; final integrated verification passed. T083 documentation and three Python/CLI data/train/infer checks pass. T082 independent installation matrix passes all21 profiles; SQL Server native import remains explicitly blocked. T078 coding and local Delta recovery pass; external dependency evidence remains open. T077 AWS examples/opaque S3 artifact copy have12 local and35 isolated-wheel checks; live host/role/S3 evidence unavailable. T075/T076 service-OAuth/host/boundary coding has31 connected checks and46 installed-wheel Snowflake checks; live host evidence unavailable. T071/T072 complete for the local Delta profile:25 installed-wheel checks including14 actual JVM/table cases. T073/T074 host probe/examples/configs have5 local checks; live host evidence unavailable. T070 bounded create-only Snowflake write coding implemented (9 local/42 clean-profile/327 I/O checks), pending live CTAS evidence. T069 external OAuth read coding implemented (10 local/32 clean Snowflake/47 coinstalled GCS+Snowflake checks); live account evidence unavailable. T068 Databricks external/native read and native create-only write coding implemented (15 connector/308 I/O checks); public capabilities remain planned pending real workspace evidence. T067 Oracle append coding implemented (11 local checks,45 clean Oracle checks), pending native service evidence. T066 Thin read coding implemented (13 SDK/local checks,31 clean Oracle-only checks); no live Oracle database. T064/T065 SQL Server read and new-table-only write coding implemented (14 read/20 write local contracts); native ODBC runtime and live database evidence unavailable. User confirms no SQL Server/Oracle databases are available. T079 enterprise policy example complete with7 public end-to-end checks. T060/T061/T062 object connector coding and clean pip profiles implemented, with public statuses planned pending approved live service/denied-identity evidence. SDK profiles pass: S3 41, ADLS86, GCS78, Oracle45. Latest combined I/O/enterprise checks:298 pass. Required task counts exclude these unverified live tasks.
- Workflow:implementation/TDD/verification first; separate review/audit milestones T033/T081/T084 deferred by user instruction.
- Latest integrated evidence:1787 native tests pass (1 external integration gate deselected,26 upstream warnings). The local Delta profile passes25 installed-wheel checks including14 actual JVM/table tests and all eight public processing operations. Final wheel/sdist build, Ruff lint/format and diff checks pass; no type checker is configured. All21 independent installation gates pass;3 documented-command tests pass (the final added Python train/infer variant was verified in that focused run after full-suite collection).
- Docker:T028 real Linux ARM64 acceptance passes after starting Docker Desktop (1 test,261.82s); image/runtime evidence recorded. T032 still needs cluster/PVC/caller-launched evidence. Other external host/connector evidence still needs an authorized existing environment.
- Remaining acceptance:17 tasks require unavailable live service/host/native-runtime evidence (including T078 external dependencies); T033/T081/T084 are the3 formal review milestones deferred by the user. OptionalT080 needs an approved business dataset and is not a required blocker.
- Nothing pushed, published, deployed or provisioned.

## Outcome and Scope

Build a generic pip-installable Python library with Python/CLI entry points. The user selects engine, task, algorithms, metric, tuning bounds, and outputs in config.
Run only listed candidates with versioned overridable default search ranges. Permit cross-engine training only with explicit bounded transfer.
Return evaluated model/evidence by default; optionally return a distinct full-data-refitted model while preserving the original report.

All named connectors, Spark/pandas/Polars/DuckDB, classification/regression/forecasting/clustering, requested model families, result destinations, and optional MLflow are first-release scope.
Implementation is incremental, but examples and milestones are not smaller releases.

Users/platforms provide and launch the environment: local, container/Kubernetes, AWS-hosted, Databricks, or compatible Snowflake Python/container hosts.
The library does not provision infrastructure or submit/manage remote jobs.

## Authoritative Inputs and Current State

- [Confirmed intent](../docs/intent/generic-data-ml-library.md): explicitly confirmed during the interview.
- [Capability map](../CAPABILITY-MAP.md): stable eight module ids and provider dependency direction.
- Module specs: [core](../SPEC-core-contracts.md), [I/O](../SPEC-data-io.md), [processing](../SPEC-processing.md), [AutoML](../SPEC-automl.md), [lifecycle](../SPEC-model-lifecycle.md), [workflow](../SPEC-workflow.md), [execution](../SPEC-execution.md), [examples](../SPEC-recipes.md).
- [Idea/reference notes](../docs/ideas/portable-data-automl-framework.md): selective inspiration only.
- Implemented: base/config/core contracts, Python/CLI workflows, native pandas/Polars/DuckDB CSV plus pandas Parquet, Spark processing, bounded explicit local transfer, and local forecasting/classification/regression/clustering with trusted artifacts. Further model families/connectors and external-host verification remain incomplete; evidence lives in the backlog.
- Keep this incomplete plan updated in place, retaining original task ids and evidence.

## Decisions Resolved by the Interview

| Decision | Confirmed behavior |
|---|---|
| Delivery | Pip-installable library; Python and CLI in the user's current host |
| Dependencies | Lightweight base and optional backend extras |
| First-release scope | All named connectors, all four processing engines, all four ML tasks |
| Engine/task | Explicit config; no automatic inference or silent switching |
| Algorithms | Only listed candidates; even a baseline must be listed |
| Selection metric | Explicit user choice; validate for the task |
| Hyperparameters | Library default ranges with validated user overrides |
| Cross-engine ML | Explicit supported transfer with enforced size limits |
| Returned model | Evaluated pipeline by default |
| Optional refit | Explicit full-data refit, distinct artifact, preserved evaluated report |
| Orchestration | User/platform responsibility; no provisioning or remote-job management |
| Use cases | Equal-status examples; no business-specific release definition |

These are settled product requirements. Do not leave them as unanswered gates or reopen them as implementation defaults.

## Architecture

1. One distribution, provider-owned interfaces, optional dependencies; no universal dataframe facade or scheduler service.
2. Core owns versioned config/references/errors/results. Runtime/context preparation invokes workflow; workflow does not import host execution.
3. Data-only execution imports no ML packages. Installed packages do not expand algorithm selection.
4. Explicit capability declarations cover exact engine/algorithm/connector/host versions. Each named capability needs real evidence, while unsupported pairs reject.
5. Validate config offline; resolve credentials and access external services only when execution requires them.
6. Fit preprocessing per training fold; select from validation/CV/declared clustering assessment; preserve untouched supervised/time-series test assessment.
7. Default returned artifact is the evaluated pipeline. Full-data refit uses selected parameters only, refits preprocessing separately, and links its artifact to the original model/report without relabeling scores.
8. Default no replacement and no blind append retry; use commit receipts and immutable model bundles.
9. Reuse host-owned sessions without unexpectedly stopping or reconfiguring them. Limits/cancellation concern library-owned work, not external job lifecycle.
10. No infrastructure management SDK, remote submit/status/cancel API, automatic production promotion, hosted UI, or model serving.

## Dependency Graph

Arrows mean foundation/provider → consumer; implementation can land a minimal vertical path before all providers exist.

```mermaid
flowchart TD
    core[core-contracts] --> io[data-io]
    core --> processing[processing]
    core --> lifecycle[model-lifecycle]
    core --> automl[automl]
    processing --> automl
    io --> workflow[workflow]
    processing --> workflow
    automl --> workflow
    lifecycle --> workflow
    workflow --> execution[execution]
    execution --> recipes[recipes]
```

The exact task graph is every task's Dependencies field. Display order is topological; stable ids are not numerically ordered after inserting T085–T087 before their consumers.
Contract tests may use fakes to verify interfaces. Production implementations may not use stubs to claim support or success.

## Task Index

87 tasks: 86 required and optional T080. Current status and acceptance evidence are maintained in the backlog.
Checkpoints follow every three displayed tasks; task details/status live only in [todo.md](todo.md).

| Stage | Ordered task ids | Deliverables |
|---|---|---|
| 01 | [T001](todo.md#t001), [T002](todo.md#t002), [T003](todo.md#t003) | Record remaining implementation defaults; Bound installation and host compatibility; Create an installable minimal package |
| 02 | [T004](todo.md#t004), [T005](todo.md#t005), [T006](todo.md#t006) | Validate configuration through the CLI; Define serializable run and artifact contracts; Reject unsupported or denied work before access |
| 03 | [T087](todo.md#t087), [T007](todo.md#t007), [T008](todo.md#t008) | Require explicit ML intent in config; Read a schema-checked local CSV; Apply the example's stateless pandas steps |
| 04 | [T009](todo.md#t009), [T010](todo.md#t010), [T011](todo.md#t011) | Publish local CSV results safely; Run a data-only workflow through providers; Expose local workflow execution |
| 05 | [T012](todo.md#t012), [T013](todo.md#t013), [T014](todo.md#t014) | Prove the complete CSV data path; Add a Parquet round trip; Validate one forecasting acceptance fixture |
| 06 | [T015](todo.md#t015), [T016](todo.md#t016), [T086](todo.md#t086) | Evaluate a causal baseline forecast; Fit an ARIMA forecasting candidate; Resolve versioned default tuning domains |
| 07 | [T017](todo.md#t017), [T018](todo.md#t018), [T019](todo.md#t019) | Select models with a bounded validation search; Enforce training deadlines and cancellation; Preserve the evaluated selected pipeline |
| 08 | [T021](todo.md#t021), [T022](todo.md#t022), [T085](todo.md#t085) | Publish complete local model bundles; Load trusted forecasting pipelines; Refit the selected pipeline only when configured |
| 09 | [T020](todo.md#t020), [T023](todo.md#t023), [T024](todo.md#t024) | Compose a training workflow; Run inference from an immutable bundle; Deliver the local forecasting recipe |
| 10 | [T025](todo.md#t025), [T026](todo.md#t026), [T027](todo.md#t027) | Harden workflow failure and retry semantics; Record safe, useful run events; Verify a clean local installation milestone |
| 11 | [T028](todo.md#t028), [T029](todo.md#t029), [T030](todo.md#t030) | Demonstrate user-owned container invocation; Accept an existing host context; Expose the public Python invocation API |
| 12 | [T031](todo.md#t031), [T032](todo.md#t032), [T033](todo.md#t033) | Honor process cancellation and resource ownership; Verify user-launched Kubernetes invocation; Review the first integrated development milestone |
| 13 | [T034](todo.md#t034), [T035](todo.md#t035), [T036](todo.md#t036) | Specify common transformation semantics; Extend pandas row transformations; Support pandas joins and aggregates |
| 14 | [T037](todo.md#t037), [T038](todo.md#t038), [T039](todo.md#t039) | Build causal forecasting features; Fit reusable preprocessing inside a training fold; Add Polars row operations |
| 15 | [T040](todo.md#t040), [T041](todo.md#t041), [T042](todo.md#t042) | Add Polars relational operations; Add DuckDB row operations; Add DuckDB relational operations |
| 16 | [T043](todo.md#t043), [T044](todo.md#t044), [T045](todo.md#t045) | Add Spark row operations; Add Spark relational operations; Allow only explicit bounded training transfers |
| 17 | [T046](todo.md#t046), [T047](todo.md#t047), [T048](todo.md#t048) | Implement explicit classification evaluation; Fit scikit-learn classification candidates; Prove generic classification acceptance |
| 18 | [T049](todo.md#t049), [T050](todo.md#t050), [T051](todo.md#t051) | Implement explicit regression evaluation; Fit scikit-learn regression candidates; Implement explicit clustering assessment |
| 19 | [T052](todo.md#t052), [T053](todo.md#t053), [T054](todo.md#t054) | Fit a clustering candidate; Add XGBoost candidates; Add Prophet forecasting |
| 20 | [T055](todo.md#t055), [T056](todo.md#t056), [T057](todo.md#t057) | Add PySpark ML candidates; Support group-aware and temporal CV; Track model comparisons in MLflow |
| 21 | [T058](todo.md#t058), [T059](todo.md#t059), [T060](todo.md#t060) | Pin registry aliases to immutable models; Define object-store transfer semantics; Read and publish S3 datasets |
| 22 | [T061](todo.md#t061), [T062](todo.md#t062), [T063](todo.md#t063) | Read and publish ADLS datasets; Read and publish Google Cloud Storage datasets; Define transactional database I/O contracts |
| 23 | [T064](todo.md#t064), [T065](todo.md#t065), [T066](todo.md#t066) | Read SQL Server tables and queries; Write SQL Server results safely; Read Oracle tables and queries |
| 24 | [T067](todo.md#t067), [T068](todo.md#t068), [T069](todo.md#t069) | Write Oracle results safely; Read and write Databricks catalog tables; Read bounded Snowflake datasets |
| 25 | [T070](todo.md#t070), [T071](todo.md#t071), [T072](todo.md#t072) | Write Snowflake result tables; Read and publish Delta tables; Merge Delta results with declared keys |
| 26 | [T073](todo.md#t073), [T074](todo.md#t074), [T075](todo.md#t075) | Install the library in a Databricks host; Verify current-host Databricks execution; Invoke the library inside a Snowflake-supported host |
| 27 | [T076](todo.md#t076), [T077](todo.md#t077), [T078](todo.md#t078) | Guard Snowflake host capability boundaries; Verify user-managed AWS-hosted invocation; Verify source provenance and commit recovery |
| 28 | [T079](todo.md#t079), [T080](todo.md#t080), [T081](todo.md#t081) | Demonstrate enterprise policy templates; Optionally assess a user's business dataset; Audit the full first-release capability inventory |
| 29 | [T082](todo.md#t082), [T083](todo.md#t083), [T084](todo.md#t084) | Verify optional environment installations; Finish user-facing configuration documentation; Review generic first-release acceptance |

## Development Milestones and Release Gate

- T012: generic data-only CSV path; not release completion.
- T024: one forecasting example with explicit intent and evaluated/refitted artifacts; not a forecasting-first product.
- T027/T030: tested local install and public Python/CLI API.
- T032/T033: user-launched host compatibility milestone, not all runtime support.
- T034–T058: common engine semantics, explicit transfers, all task protocols, model families, and MLflow lifecycle.
- T059–T078: all requested connector/output profiles and user-hosted Databricks/Snowflake/AWS invocation.
- T081–T084: full inventory evidence, optional-install profiles, documented generic examples, and first-release review.
- Optional T080: a user's real-data quality test. Lack of one business dataset cannot block a generic library release or substitute for required capability checks.

No numbered milestone may declare first-release completion until the full required inventory and all four task families have verified supported combinations.

## Verification and Definition of Done

Each task needs its <=3 acceptance criteria, meaningful behavior/failure tests, compatibility with completed paths, and truthful documentation/evidence.
Keep prospective file scope <=5; split before implementing if actual work exceeds a focused session.
Do not skip/delete tests or reduce correctness to pass. Focused checks come first; broaden at stage checkpoints or when changes expose regression risk.

Proposed commands after package implementation:
```sh
python3 -m pip install -e '.[dev]'
python3 -m build
python3 -m ruff check src tests
python3 -m ruff format --check src tests
python3 -m pytest -m 'not integration' -q
```

Commands in pending tasks are prospective; completed tasks record their actual executed checks.
Run optional suites in the correct pinned environment. Real connector/host checks require an existing authorized test environment; unavailable evidence remains incomplete, never a mocked/skipped pass.
Use small synthetic generic acceptance fixtures. Numerical tolerances and example horizons are fixture-specific, not implicit user model-selection defaults.
For user-owned container/Kubernetes/platform examples, the caller launches the process; library calls themselves must make no job-management requests.
Review all required task evidence before release work. This plan does not publish a package, push an image, merge code, or deploy resources.

## Spec Acceptance Traceability

Numbers refer to the revised specs' numbered success criteria.

| Spec | Criteria | Primary tasks |
|---|---|---|
| core-contracts | 1–2 validation/offline isolation | T003–T004, T011–T012 |
| core-contracts | 3–4 serialized results/states/errors | T005, T025–T026 |
| core-contracts | 5–7 policy/redaction/explicit intent | T006, T026, T079, T087 |
| data-io | 1–2 formats/nonreplacement | T007–T009, T013 |
| data-io | 3–7 errors/retry/live provider semantics | T006, T025, T059–T072, T078 |
| processing | 1–3 real-engine semantic parity | T008, T034–T036, T039–T044 |
| processing | 4–7 leakage/causality/transfer/signatures | T022, T037–T038, T045, T056 |
| automl | 1–2 explicit candidates/defaults/overrides | T015–T017, T086–T087 |
| automl | 3–5 ranking/evaluation/limits | T014–T019, T038, T056 |
| automl | 6 all task/model families | T046–T055 |
| automl | 7 optional refit/evaluated identity | T019, T022, T085 |
| automl | 8–9 transfer/listed baseline | T015, T017, T045 |
| model-lifecycle | 1–4 roundtrip/trust/alias/optional install | T021–T023, T027, T058 |
| model-lifecycle | 5–8 tracking/inference/distinct refit | T023, T025, T057–T058, T085 |
| workflow | 1–3 generic flows/preflight | T006, T010–T012, T020, T023 |
| workflow | 4–8 failures/retries/cancel/provenance | T025–T026, T031, T078 |
| workflow | 9 explicit selection/transfer/refit | T020, T045, T085–T087 |
| execution | 1–4 pip/API/isolation/context | T003, T027, T029–T031, T082 |
| execution | 5–7 user-managed hosts/no job control | T028, T032, T073–T077 |
| recipes | 1–4 generic examples/explicit intent/evaluation | T012–T024, T046–T052, T086–T087 |
| recipes | 5 complete named inventory | T034–T078, T081 |
| recipes | 6–7 bounded transfer/refit | T045, T085 |
| recipes | 8–10 host/negative/config usability | T025–T033, T073–T077, T083 |

## First-Release Capability Coverage

| Required capability | Tasks |
|---|---|
| CSV/Parquet | T007–T013 |
| S3/ADLS/GCS | T059–T062 |
| SQL Server/Oracle | T063–T067 |
| Databricks/Snowflake ingestion and tables | T068–T070 |
| pandas/Polars/DuckDB/Spark | T008, T034–T044 |
| Classification/regression/clustering | T038, T046–T052 |
| ARIMA/Prophet | T014–T019, T054 |
| scikit-learn/XGBoost/PySpark ML | T047, T050, T052–T055 |
| Default search ranges and only-listed tuning | T017, T086–T087 |
| Explicit bounded cross-engine training | T045 |
| Evaluated/default and optional full-data refit | T019–T024, T085 |
| CSV/Parquet/table/database/Delta results | T009, T013, T059–T072 |
| MLflow tracking/registry | T057–T058 |
| Pip/Python/CLI, optional installs, host ownership | T003, T011, T027, T029–T031, T082 |
| User-launched containers/Kubernetes | T028, T032 |
| Existing Databricks/Snowflake/AWS hosts | T073–T077 |
| Policies/run evidence/generic docs | T006, T026, T079, T081–T084 |

## Retained Task IDs and Scope Corrections

- T001/T002 now address engineering defaults and existing host compatibility; resolved product questions are no longer approval blockers.
- T029–T031 now implement host context, public Python invocation, and process cancellation instead of job rendering/submission/status APIs.
- T073–T077 now install and invoke inside user-provided hosts; they do not control Databricks/Snowflake/AWS resources.
- T080 is optional user-specific business evidence and is removed from the first-release dependency chain.
- T085–T087 make optional full-data refit, overridable default domains, and explicit selection requirements independently testable.
- Existing ids and unchecked state are preserved; the dependency order is regenerated and validated. No unrelated plan is replaced.

## Remaining Implementation Choices

These are not unresolved product intent:
- Package name, supported Python versions, schema library, config limits, and extras names.
- Concrete small supported algorithm variants per task/backend, versioned default ranges, compatible dependency pins, and serializer trust policies.
- Actual provider/host profiles, credentials/identity methods, SQL versions/transaction guarantees, CPU architectures, and numerical tolerances.
- Common engine type/null/time/precision semantics where implementations differ.
- Optional user-specific data/quality checks, separately authorized by the user supplying those inputs.

Routine engineering choices can be proposed and recorded during implementation. Do not silently change confirmed scope to solve a dependency or host limitation.
A missing entire named capability blocks first-release completion; an unsupported combination is documented and rejected.

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Installability confused with execution compatibility | Test real installed provider/host combinations and isolate dependency profiles. |
| Examples become a narrow release definition | T081/T084 require the complete named inventory and all four tasks. |
| Search expands beyond user intent | Config/registry/search tests reject inferred tasks, unlisted algorithms, and silent variants. |
| Driver memory exhaustion from cross-engine ML | Explicit supported routes, enforced row/byte limits, reject unknown unsafe size before collection. |
| Refit makes reported quality misleading | Separate immutable evaluated/refitted identities, original report, and fit cutoffs. |
| Data leakage | Fold-local preprocessing, causal/group/time cases, untouched assessment, immutable evidence. |
| Unsafe retries/data loss | Nonreplacement defaults, commit receipts, no blind append replay. |
| Cancellation disrupts host sessions | Track ownership and stop only library-owned work. |
| Live accounts unavailable | Leave the affected capability unverified; independent work can proceed, but missing required evidence blocks release. |

## Review Boundary

The user authorized autonomous incremental implementation, TDD, review/fix and simplification. T001–T015 and T087 are complete; the backlog records verified scope.
Further implementation follows the remaining dependencies. External package publishing, provisioning, remote job management and deployment are not authorized by these local implementation tasks.

## Execution status — autonomous completion

- Scope: complete T005–T087 in dependency order (T080 optional), preserving T001–T004.
- Baseline: clean `codex/library-core` at 16553d6; no applicable AGENTS.md found in repository or parent paths. Existing suite: 86 tests.
- Checks: `.venv/bin/python -m pytest`, Ruff check/format, `build --no-isolation`, `git diff --check`. No type checker configured.
- Current slice: T026 safe run/stage/trial/output events after completed T025 failure/retry semantics. T001–T025, T085–T087 completed with acceptance evidence.
- Workflow: focused RED/GREEN → five-axis review/mutation check → fix → simplify only when useful → recheck → atomic local commit. No push, merge, deploy, or provisioning.
- Pending: T026–T084 in dependency order; T080 is optional. No other later capability is claimed implemented.
- External evidence: real Kubernetes/AWS/Databricks/Snowflake/database/cloud-service checks need existing authorized environments; continue independent local work. Optional T080 needs user data and is not required for release.
- T005a: 6 error-contract tests pass (92 total); RED confirmed missing module, plus unhashable-code regression. Message-guard mutation caught. Ruff/build pass. Five-axis review: no actionable findings; no simplification justified. Mutation restored and focused suite rechecked.
- Findings: malformed code list initially escaped as TypeError; fixed with boundary type check. Later task evidence remains pending.

- T005b: 22 reference/result tests, 114 total; missing contracts and five boundary failures reproduced RED. Assessment attribution mutation detected. Ruff/format/build pass. Review fixes: strict integer schema versions and absolute credential-free URIs. Re-review: no unresolved actionable findings.
- Verification note: a restored same-size mutation briefly reused stale bytecode; source was correct, cache removed and focused/full suites passed. Later mutation runs clear affected bytecode explicitly.

- T005 completed: 47 added tests /133 total, Ruff/format/build pass; all review findings fixed and re-reviewed. T005c preserves commit identity, safe terminal outcomes and UTC metadata. Retry-guard mutation caught. No further simplification justified. No configured type-check command exists.

- T006a in progress: 15 focused tests pass; review found URI forms without authority and aggregate diagnostic size leakage/overrun. Reproduced failures and fixed URI parsing and aggregate budget; re-review passed with no remaining actionable findings. Lazy wrappers/public_error tests cover sentinel values and internal causes.

- T006a complete slice (T006 still pending preflight):148 full-suite tests, Ruff/format/build pass; sensitive-key mutation detected5 failures and restored/rechecked. No simplification clearly improves the scoped code.

- T006b dependency-diagnostic slice: optional validated package/version/extra/reason metadata; missing API reproduced RED,7 error tests/149 total pass. Five-axis self-review: no actionable findings; no simplification justified. Ruff/format/build pass. T006c preflight is next (T006 not yet complete).

- T006c complete:17 preflight cases/166 total pass; planned/verified/unsupported, exact version remedies, policy-before-access, formats, transfers and prediction provenance covered. Nine failures detected by status-guard mutation; restored and full suite rechecked. Independent re-review: no actionable findings. Ruff/format/build pass; no further simplification justified.

- T087 split before implementation: a) explicit fields/defaults/metric semantics (config, new contract tests, updated prior intent fixture, docs, status); b) exact provider rejection paths and only-listed candidate registry proofs; c) acceptance evidence. T087a20 tests pass; stricter semantics update former generic-metric fixture to explicit task-valid choices. Review passed with no actionable findings; no simplification justified.

- T087a verified:186 tests, Ruff/format/build pass; duplicate-guard mutation caught16 failures, restored and20 focused tests pass. T087 remains incomplete until exact provider rejection/registry criteria are verified.

- T087 completed:26 explicit-intent tests,192 full-suite tests; Ruff/format/build pass. Candidate-field-path mutation caught4 failures, source restored/rechecked. Independent review: no actionable findings; no simplification justified. Backend acceptance remains pending actual providers.

- T007 split: a) attach optional in-process native handles to DatasetRef via private storage (JSON remains metadata only), preserving provider read→DatasetRef contract; b) pinned pandas optional dependency and strict local CSV reader/fixtures; c) compatibility/docs/evidence. No universal dataframe operations or hidden conversion.

- T007a complete slice: DatasetRef private native binding with source unchanged and metadata-only JSON restored; RED missing API then23 core type tests/193 total pass. Five-axis self-review found no actionable issue; no simplification justified. Ruff/build pass. CSV reader and pandas profile still pending; T007 remains unchecked.

- T007b complete slice: strict local CSV reader and Reader protocol; pandas extra installed/verified (pandas3.1.1, numpy2.4.6, python-dateutil4.0.0, tzdata2026.6).30 CSV tests/223 total pass. Review regressions fixed malformed encoding and implicit date-null conversion; nonregular/remote inputs and malformed rows reject. Row-width mutation caught1 targeted failure; restored/rechecked. Independent review: no actionable findings; Ruff/format/build pass. T007c docs/evidence pending; no source snapshot guarantee.

- T007 completed:30 real CSV tests/223 total, optionalprofile install, lint/format/build and docs sample verification pass. Five-axis reviews clean after fixes; separate exception simplification rechecked. No platform/large-data/snapshot evidence claimed. T008 is next.

- T008 complete implementation slice:23 real pandas operation tests/248 total; named select/cast/sort, null/type/time/stability and immutable-input cases pass. Missing module RED then implementation; finite-guard mutation detected5 failures and restored. Independent review clean (proposed NaN issue disproved end-to-end; regressioncoverage added toCSV separately). Ruff/format/build pass; no simplification clearly improves current code. Docs/status checkpoint next.

- T008/C03 completed: all local evidence reviewed; no first-release completion claim.9 required tasks complete,77 required remain, plus optional T080. Next T009→T010→T011→T012 is the integrated local data path. External verification remains explicitly pending.

- T009 split: a) generic atomic local publisher/receipts; b) pandas CSV writer through its provider contract; c) docs/evidence. T009a complete:9 local filesystem cases/257 total; missing module RED, row-count regressions fixed, no-clobber mutation detected4 failures and restored. Independent re-review clean; no simplification justified; Ruff/format/build pass. T009 remains incomplete until CSV writer acceptance. Atomic visibility only; directory fsync/crash/cancellation recovery not claimed.

- T009b complete implementation slice:13 real CSVwriter tests plus9 publication cases/270 total pass. Writer RED preceded behavior; nonmidnight-date loss reproduced/fixed; UnicodeCSVparser selection made explicit and tested with warningsaserrors. Datatype/nullcollision/empty/overwrite/serializationfailure/policy tests pass. Dateguard mutation caught2 failures; restored/rechecked. Independent review clean; no further simplification justified after sharedframing/path extraction in separate811084c. Ruff/format/build pass. T009c docs/evidence next.

- T009 completed:270 full-suite tests and required lint/format/build pass; acceptance/evidence/docs reviewed with no actionable findings.10 required tasks complete,76 required remain plus optional T080. Next T010 composes providers without runtime imports or ML dependencies.

- T010 split: a1) public I/O validation/capabilities; a2) public processing validation; b) provider set and dependency-ordered data runner; c) integrated acceptance/docs. T010a1 passes272 tests, Ruff/format/build; independent review clean. No simplification justified. Remaining T010 work is unchecked.

- T010a2 complete slice: public processing validation, shared canonical preparation, pure parameter/arity errors rejected before dataset access.7 missing-API failures reproduced RED;30 focused/279 full tests pass, Ruff/format/build pass. Independent review clean; temporal-format guard mutation caught2 failures and restored/rechecked. No further simplification justified. Runner remains pending.

- T010b complete implementation slice:20 workflow contracts/299 total pass; provider snapshots and complete preflight, topological data graph, safe failed/skipped stages and independent branches, typed lineage and truthful per-sink receipts, backend-free imports. Missing modules reproduced RED. Review found foreign failure receipts;2 RED regressions fixed via shared identity/mode validation; independent re-review clean. Skip-guard mutation caught2 failures and restored/rechecked. Ruff/format/build pass. No further simplification justified; T010 docs/evidence next.

- T010 complete:20 workflow/299 total tests, Ruff/format/build pass. Final diff and connected contracts reviewed after receipt fixes; no unresolved findings.11 required tasks complete,75 required remain plus optional T080. Next T011→T012→T013; no remote compatibility claimed.

- T011 implementation slice:16 real CLI/local cases/315 total pass, Ruff/format/build pass. Missingexecutionmodule andCLIcommand reproduced RED. Review regressions fixed malformedURI rejection and relativefileURI cwd dependency; numericUUID attempt IDs, metadata collision guards and actual optionaldependency identity verified. Reservedmetadata-guard mutation caught2 failures; restored/rechecked. Independent final review clean. Run IDs scoped to output-dir/run-id, every existing reservation rejects; actual cancellation remains T031 (130 mapping verified only). Docs/simplification checkpoint next.

- T011 completed:16 CLI/local contracts/315 total tests and required checks pass. Separate provider-list simplification rechecked33 affected cases and review clean.12 required tasks complete,74 required remain plus optional T080. Next T012 supplies clean-install recipe evidence, then T013 Parquet.

- T012 implementation/acceptance slice:4 clean-install e2e cases/319 full-suite tests pass; Ruff/format/build pass.3 missingexample failures reproduced RED; freshwheel standardpip install verifies exact CSV result, YAML-only path changes and no outputs on invalid config. Review found missing offlinebuildbackend in devextra; actualfreshdeveloper RED reproduced, pinnedHatchling declared, freshdev install/build GREEN. Final independent review clean; no runtimechanges or additional simplification justified. Offlinewheelhouse bootstrap documented; no skippedchecks. Docs/status checkpoint next.

- T012 complete:319 full tests and required checks pass; fresh runtime/dev installs and quickstart match actual output.13 required tasks complete,73 required remain plus optional T080. T013 next; no remote host support claimed.

- T013 prerequisite checkpoint: installed PyArrow26.0.1 (officialPython3.11+ release) and extracted shared localpathvalidation. Newoptionalbackend exposed4 prior NaN failures: Arrow-backed StringDtype masks textNaN on numericcast. Minimal2storage reproduction confirmed. Fixedreader/processing/writercastboundaries to reject newlyintroducednulls; writerextraRED reproduced too.6 explicitstorage regressions/325 full tests pass; Ruff/format/build pass. Nullguardmutation caught3 failures; restored83 affectedcases pass. Independent review clean. Pinnedparquetextra declared; actualParquetproviderstillpending. No skippedchecks or weakenedassertions.

- T013 reader slice:9 actualParquet contracts/334 full tests pass, Ruff/format/build pass. MissingmoduleRED preceded local singlefile/schema/type validation; exactlargeinteger/null/empty/Unicode/Decimal/date/UTC preservation verified. Finiteguardmutation caught2 failures; restored/rechecked. Independent review clean; no simplification justified. Writer, runtimecomposition and formatparity remain pending (T013 unchecked).

- T013 writer slice:25 nativeParquet contracts/350 full tests pass; Ruff/format/build pass. MissingwriterRED preceded implementation. Review found UTC-based awaredate drift; +14offsetRED fixed by validated calendar-date extraction, +/-offset/null/source-immutability tests pass. Nonmidnightguardmutation caught1 failure and restored/rechecked; removing only .date() was behavior-equivalent under the new scalar-list Arrowconversion, so not counted as detected. Independent final review clean; no further simplification justified. Runtimeformatselection/CSVparity anddocs remain pending.

- T013 runtime/parity slice:4 actualCSV/Parquet input-output permutations and cleanpandas-only missingArrowextra rejection verified;355 full tests pass, Ruff/format/build pass.3 missing-provider failures reproduced RED. Exactschema/values/nulls/receipts and selectedArrowversion verified. Reader-selectionmutation caught2 failures; restored/rechecked. Independent review clean; no further simplification justified. Documentation/acceptance checkpoint next.

- T013 final schema review: nonnullablevalue guard did not persist physicalfieldnullability.1 RED roundtrip regression fixed explicitArrowfield schema and readernullabilitymetadata.26 Parquet/30 format-focused/356 full tests pass; Ruff/format/build pass. Nullabilitymutation caught1 failure; restored/rechecked. Independent final review clean; no further simplification justified.

- T013 complete:356 full tests and required checks pass; native format/type/nullability/date/precision evidence reviewed.14 required tasks complete,72 required remain plus optional T080. Next T014 forecastdatafixture then explicitcausal candidates; broader first-release inventory remains pending.

- T014 implementation slice:27 forecastdata cases/383 full tests pass; Ruff/format/build pass, helper included inbuiltwheel anddocumentedYAMLsplit validated. MissingmoduleRED preceded675/28/28 fixture validation.3 boundaryRED cases fixedfrequencyoverflow andcomplex targets; alternatecolumns/2hourfrequency/horizon2 demonstratesconfiguration-driven behavior. Complete-gridmutation caught1 failure; restored/rechecked. Independent review clean; no further simplification justified. No fitting/group/backtesting support claimed.

- T014/C04/C05 complete:383 full tests and all configured checks pass; finalreviewclean.15 required tasks complete,71 required remain plus optional T080. Next T015 explicitlylistednaive forecast candidate, T016 ARIMA, T086 domains. No firstreleasecompletion claim.

- T015 accounting slice complete:6 new metadata cases/389 full tests, Ruff/format/build pass. Missingseed/fitcount/duration/splitidentity fields reproduced RED; optionaltypedfields preserveunknownNone and existingrecords. Independent review clean; no simplification justified. Candidate fitting/evaluation stillpending, so T015 remainsunchecked.

- T015 nativecandidate slice:17 modelcases/406 full tests pass; Ruff/format/build pass. MissingmoduleRED and actualns/us JSONroundtripdtypeRED fixed via canonicalmicrosecondcutoff; strictnumeric/horizon/frequency/overflow and precision checks verified. Cutoffguardmutation caught1 failure; restored/rechecked. Independent review clean; no simplification justified. Candidateonly, no workerlimits/artifactpublication claimed; baselineevaluation/accounting linkage next.

- T015 evaluation slice:15 baselinecontracts/421 full tests pass, Ruff/format/build pass. MissingmoduleRED preceded only-listed/capability/MAE validation; returnedpredictions scoring regression reproduced/fixed. Core fit/seed/split/duration/source metadata verified; heldout/test target changes cannot alter state/validation improperly. Training-on-validationmutation caught5 failures; restored/rechecked. Independent review clean; no simplification justified. Primitiveonly; boundedsearch/deadline/fullassessment/persistence remain later.

- T015 complete:421 full tests and all configured checks pass, finalreviewclean.16 required tasks complete,70 required remain plus optional T080. Next T016 ARIMA candidate, then T086 versioned domains. CLItrain remainsunsupported untilT020; externalchecksremainpending.

- T016 prerequisite: shared immutable forecast-origin validation extracted in separate8ab68d4;421 tests, lint/format/build, self/independent review clean, behavior preserved.
- T016 native slice in progress:34 actualARIMA cases; missingmoduleRED then nativefit/forecast implementation. Independent review identified mutable nested fittedparameters; mutationRED reproduced/fixed with frozen tuple/scalarparameterstate. Final455 full tests, Ruff/format/build pass; convergenceguardmutation caught1 failure and source restored/rechecked. Final independent review clean; no further simplification justified. Capability/evaluation integration and T086 domains remain unchecked.

- T016 evaluation/simplification complete:45 ARIMA cases/466 full tests, Ruff/format/build pass.11 missing-API RED tests preceded capability/evaluation behavior. Exact13-package arima profile recorded; heldout mutations and independent MAE prove causal fits. Train-on-validation mutation caught1 failure, restored/rechecked. Duplicate preflight/metric guards simplified separately bf0e071, final independent review clean.
- T016 complete:17 required tasks complete,69 required remain plus optional T080. Current slice T086 versioned domains, then T017 search/T018 enforceable workers/T019 assessment. Training CLI/external profiles remain pending; no release completion claim.

- T086/C06 complete:27 domaincases/493 full tests, Ruff/format/build pass; documented YAML executed. MissingmoduleRED preceded finitegridresolver. Direct-MLSpec duplicatecandidate gap reproducedRED/fixed with sharedcoreintentchecker; existing225core+resolver tests pass. Conflictguardmutation caught1failure, restored/rechecked. Independent final review clean; no further simplification justified.18 required tasks complete,68 required remain plusoptionalT080. CurrentT017 search, thenT018workerlimits andT019assessment; no wholedeadline/fulltrainingclaim yet.

- T017 selection slice:9 rankingcases/502 full tests, Ruff/format/build pass. MissingmoduleRED preceded strictdirection/finitecompletedstableties/nowinner logic. Tie-conditionmutation caught1failure, restored/rechecked; independent review clean. No simplification justified. T017 search remains unchecked; nativeexecution/budgetintegration next.

- T017 search implementation in progress:12 real-grid/onlylisted/trialcap/failure/testisolation cases,514 full tests before finalfix. Review found failedtrialsplitidentity omitted despite known metadata; regressionRED reproduced/fixed by sharedcanonicaldigest with successful evaluation, sourceversion sensitivity verified.153 AutoML tests pass. Trialcapmutation caught2failures, restored/rechecked. Final fullsuite/review pending; workerlimits remainT018.

- T017 complete:15 nativesearch/9selection cases,517 full tests; Ruff/format/build pass. Final equal-MAE integration coversbothconfiguredorders. Sharedsplitdigestfix +furtherreview clean; no simplification justified.19 required taskscomplete,67requiredremain plusoptionalT080. NextT018 reusable budget/ownedworkerstop, thenT019assessment; no hardtimeout/fulltraining/releasecompletionclaim.

- T018 budget primitive slice:16 controlledclock/callback/limitcases,533 full tests; Ruff/format/build pass. MissingmoduleRED preceded monotonic sharedbudget; oversizedinttimeout reviewRED fixed guardedfloatconversion. Exact-expiryconditionmutation caught2failures, restored/rechecked. Independent finalreviewclean; no simplification justified. T018 remainsunchecked untilownedworker/process-stop/searchintegration andassessment/refit reuse are verified.

- T018 ownedworker slice in progress:15 actualprocess cases/16budgetcases pass. MissingworkerAPI9RED preceded isolatedinterpreter/privateIPC/processgroups; childexitguardmutation caught1failure and restored/rechecked. Review found leader-only cleanup left SIGTERM-ignoring descendants alive;3 real RED cases (deadline/normal/abruptleaderexit) reproduced/fixed via fullgroup TERM/KILL confirmation. NativeARIMAhandletransfer,700/600privacy, safeerrors/outputsuppression,unserializablejobrejection,callback-failurecleanup verified. Final548 full tests, Ruff/format/build pass; independent finalreviewclean, no simplification justified. Search/assessment/refit integration remainsunchecked.

- T018 search integration in progress:9 initial missingAPI RED cases preceded sharedbudget/ownedworker wiring;29 limits tests now pass, plus existing24 search/selection contracts through realworkers. SearchStopped/SearchFailed retain completed/interrupted/fataltrial evidence; unknown interruptedfitcounts remainNone. Consumedbudgetguardmutation caught1failure, restored29green. Hostcallbacks stayparent-only, unsupportedworker rejectsbeforedata. Initial561 full tests and checks pass; review found suppliedbudget couldbypass context/limit.3 newRED regressions reproduced andfixed by strictowner/relativeallowancebinding, shorter compatiblebudgets preserveconsumedtime.33limitscases pass; final565 full tests, Ruff/format/build pass; final independentreviewclean, no simplification justified; actualassessment/refit reuse remainsfutureverification.

- T018 search layer ready:33 limits +15 process tests and565 full tests pass; all configured checks pass. Owner/configbinding gap fixed with3 RED regressions. Remaining T018 acceptance is actual assessment/refit phase reuse (T019/T085); task remains unchecked. Next implement T019 native selected-model assessment under the existing budget, then independent T021 publishing before final durable TrainingResult integration, avoiding fabricated artifact references.19 required tasks remain complete; all67 remaining required tasks stay in scope.

- T019 native assessment slice:20 focused/585 full tests and Ruff/format/build pass, including both real naive/ARIMA models, test-target isolation, fit provenance and actual shared-budget worker stop/reaping. Current-cap stale-selection finding reproduced RED/fixed; final independent review clean. Durable TrainingResult integration still pending T021. T018/T019 remain unchecked; next independent slice is complete local model-bundle publishing.

- T019 separate simplification: shared exact-target guard, aligned finite MAE scoring and prediction-reference creation remove duplicated validation/test code.208 affected AutoML tests, Ruff/format/build pass; independent review confirms unchanged error handling and source metadata. No other simplification justified.

- T021 core payload prerequisite:2 missing-API RED tests preceded checksum-bound private serialized bytes and optional TrainingResult.pipeline metadata.33 core cases pass; score/duplicate-id guard mutations each produce expected regression failure and restored tests pass.589 full tests and Ruff/format/build pass; final independent review clean; no simplification justified. Bundle store/serializer and durable T019 linkage remain pending.

- T021 shared-filesystem prerequisite: existing local_path, atomic publish and WriteFailure moved unchanged into core/local_files.py, with compatible data-io re-exports.131 affected data/workflow/execution/e2e tests and Ruff/format/build pass; independent AST review confirms identical function/class bodies, no dependency cycle or unresolved findings. Enables lifecycle reuse without importing data-io.

- T021 completed:18 bundle-contract/607 full tests, Ruff/format/build pass. ZIP completeness, archive version and serialization-error gaps reproduced RED/fixed; staged integrity mutation caught regression and restored18green. Independent review clean; no further simplification justified.20 required tasks complete,66 remain plus optional T080. Next native persistence/trusted load and durable T019 integration; no ML workflow, public loading or external-host claim.

- T019 durable integration WIP: context-injected saver preserves module boundary; native serialized snapshot, exact evidence binding and owned-worker prediction verification feed TrainingResult with separate assessment accounting and published references. Initial620 full tests passed; model/prediction/joint/score/fit drift findings reproduced RED/fixed,625 full passed. Final-ranking drift reproduced RED/fixed. Sandbox post-SIGTERM zero-probe EPERM diagnosed with actualPID/group disappearance;17 host process tests pass outside sandbox. Conservative zero-probe-as-present fix preserves fatal delivery errors and requires ESRCH; denied-probe RED fixed.75 affected cases passed plus one fixture missingpoll, now corrected. Final integrated verification/review still pending; T019 remains unchecked.

- T019 completed:35 assessment/leakage and630 full tests, Ruff/format/build/diff checks pass. Native original-byte snapshot + exact evidence binding and owned-worker verification close all reproduced drift findings; final ranking rechecked beforepublication. Artifact saver provider callback excludedfromworkers/JSON; late stop/fatal monitor preservescompletedresult. Signal-zero deniedprobe nowconservativelywaitsforconfirmedabsence; true deliveryerrorsfatal,4 regressions green. Final independentreviewclean; no further usefulsimplification.21 required tasks complete,65 remain plus optional T080. Next T022 trusted native load, thenT085 optionalrefit andT020 workflow; T018 stayspartial untilrealrefitphase evidence.

- T022 trusted-byte prerequisite in progress:2 newcontexttrust cases and12 localread cases pass; missingAPI and unsupportedopening errorclassification reproducedRED/fixed. Outputrootdoesnotgrantreadtrust; approvedroot+capability, descriptorrelative nofollowopening, symlinkrace protection, regularfile/size bounds andsha verifiedwithoutdeserialization. 644 full tests, Ruff/format/build/diff checks pass; independent review clean and no simplification justified. Archive/native loader and task acceptance remain unchecked. Security/hardening skill applied; threatmodeldocs added; no newdependencies.

- T022 bounded decoding slice:19 missing-API RED tests preceded archive decoding and trusted read_bundle identity checks;49 affected cases pass. Four stored entries, bounded central directory/entries, duplicate-key rejection and exact evidence/checksum binding precede any native loading. Independent review clean; 663 full tests and build/format/diff checks pass. Import-layout lint finding fixed, affected49 tests rechecked; final lint clean. No further simplification justified; T022 remains unchecked.

- T022 native-profile prerequisite refactor: unchanged capability declarations moved into candidates/profiles.py so loading can use backend metadata without importing search/evaluation orchestration. Independent AST review confirms identical declarations and preserved forecasting imports;227 affected AutoML tests pass, import-layout lint corrected, format/build/diff checks pass. Behavior unchanged; no further simplification justified.

- T022 native-format slice:15 initial missing-API RED failures preceded trusted native load;23 roundtrip/boundary cases and72 lifecycle tests pass. Exact framework/runtime/backend versions, structural signatures and a separate pickle capability checked before execution; actual native type/fit/parameter/origin checked after decoding. No hidden fitting; malformed/native-identity regressions safe. Initial686 full tests passed. Review identified nativefrequency/grid and optimizer-setting mismatches; RED regressions fixed, convergence also checked. A valid offset-timezone regression reproduced RED/fixed by UTC grid comparison;30 roundtrip/79 lifecycle tests pass. Final independent re-review clean; 693 full tests and Ruff/format/build/diff checks pass. No useful simplification. Predictor still unfinished and T022 remains unchecked.

- T022 public Predictor slice WIP:18 missing-API RED failures preceded public load/predict. Explicit prediction permission, strict input metadata/native frame/future grid and no-fitting semantics verified;52 roundtrip/101 lifecycle tests pass, including separate evaluated/refit score identities and fresh subprocess no-AutoML-orchestration imports. Integrated checks/review running; no task completion claim yet.

- T022 completed:52 roundtrip/12 trust cases plus bounded decoder contracts;715 full tests and Ruff/format/build/diff checks pass. Final public-Predictor independent review clean; no useful simplification.22 required tasks complete,64 remain plus optional T080. Next T085 optional full-data refit, thenT020 training workflow; T018/C07/C08 remain partial until actual refit evidence. No external-host or full-release claim.

- T085 in progress: initial5 missing-module RED failures preceded optional full-data refit plus separate count/duration fields.5 real normal/stop cases now pass after fixing a list/tuple domain comparison mismatch. Defaultfalse performs no access/fit; true preserves evaluated identity/report/predictions and uses all40 fixture rows; native naive/ARIMA reload; consumed-budget deadline/cancellation kill/reap actual owned workers and preserve evaluated artifact. Additional pipeline-intent regressions running RED; full verification/review still pending, T085/T018 unchecked.

- T085 extended verification: pipeline task/preprocessing/metric/direction mismatches reproduced4RED and fixed before fitting.17 focused cases pass, covering both native algorithms, actual shared-budget process stop/reaping, context/allowance rejection, expiry with either flag, saver failure and late stop/fatal monitor preserving both known artifacts. Full suite and independent review running; CSV-provider end-to-end proof/docs remain pending.

- T085 verification update:19 focused/e2e cases pass, including actual CSV/YAML→search→assessment→optional refit→test-prediction CSV→trusted loaded future forecasts. A duplicate pytest module basename caused collection failure; renamed the new e2e file to test_refit_pipeline.py instead of changing global import behavior. Independent final review clean; no useful simplification.732-test prior integrated run passed; final734-test recheck running. T085/T018 remain unchecked until final results.

- T085 and T018/C07/C08 completed:19 real refit/e2e cases,734 full tests and Ruff/format/build/diff checks pass. Final independent review clean; no useful simplification after behavior fixes.24 required tasks complete,62 remain plus optional T080. Next T020 training workflow/provider composition, thenT023 inference andT024 recipe. No CLI-training or external-host completion claim.

- T020 split before implementation: a) explicit named workflow input and core returned training metadata; b) trainer/lifecycle provider contracts and pure preflight; c) actual local trainer composition; d) coordinator and failure/partial-output contracts; e) CLI/integrated evidence. Input selection must not depend on graph/list order; add optional top-level input_dataset (execution requires an explicit name) while preserving offline validation compatibility. RunResult.training carries selected/evaluated/refit metadata and associated artifacts/trials. T020a6RED→132affected tests green;740 full tests and Ruff/format/build/diff checks pass. Independent review clean; no useful simplification. T020 remains unchecked.

- T020b1 mandatory-save preflight:4 new missing/denied/wrong-engine save checks reproduced RED, then47 affected cases pass. The canonical preflight now checks save on the actual training engine and includes save in policy operations; successful existing training fixtures now explicitly provide that required capability without lowering assertions. 744 full tests and Ruff/format/build/diff checks pass. Independent review clean; no useful simplification. No data-plane changes and T020 remains unchecked.

- T020b2 provider contracts/preflight:9missing-API RED failures preceded Trainer/ModelLifecycle protocols, optional providers and required named training input.66 affected workflow/store cases pass; pure intent/save checks precede I/O validators, data-only ignores unused ML providers, fresh imports load no implementation/backend. Local save shares validation through _prepare_save while atomic publishing remains unchanged. Independent review clean;753 full tests and Ruff/format/build/diff checks pass. No useful simplification. Trainer/coordinator still pending.

- T020 pure-validation prerequisite refactor: extracted unchanged temporal intent checks into validate_forecast_spec for provider preflight without a dataset. Initial mechanical extraction misplaced the ordering guard/return and lost a cutoff reference; lint and existing tests caught both, corrected before review.105 affected forecast-data/naive/ARIMA/refit tests now pass plus Ruff/format/build/diff checks. Independent AST review confirms identical validation body/order/error paths and unchanged dataset processing; no findings or further simplification. Full suite remains753 from preceding slice; final integrated recheck follows trainer changes. T020 remains unchecked.

- T020 concrete trainer WIP:20 initial missing-API RED tests preceded LocalForecastTrainer and provider-boundary TrainingFailure.25 trainer/53 temporal+trainer cases now pass: real naive/ARIMA with both returned-model policies, one shared budget across4phases, safe trials/completed-artifact failures, late refit cancellation and fresh-process no-unlisted-backend imports. Pure temporal validation now rejects equal time/target and mismatched horizon windows before data/probe without allocating a range. Full suite/independent review running; coordinator/CLI still pending, T020 unchecked.

- T020 trainer review fix: real maxiter1 ARIMA nonconvergence reproduced CONFIG_INVALID RED; explicit no-winner handling now reports EXECUTION_FAILED while preserving the failed trial.26 trainer cases pass, Ruff/format/build/diff checks pass; independent final review clean and no useful simplification. Prior session6935 handle is missing, so fresh full suite22317 is running before checkpointing. Coordinator/CLI remain next; T020 unchecked.
- T020 concrete trainer slice verified:780 full-suite tests pass in100.35s; final independent review clean, no simplification justified.26 focused trainer cases cover both native profiles/refit policies and safe failure evidence. New coordinator contracts are being developed separately; T020 remains unchecked.

- T020 coordinator WIP:8 unsupported-kind RED contracts preceded provider-based training coordination.53 workflow tests now pass, including real CSV→prepared named input→native trainer→immutable store→heldout predictions for both refit policies. Mandatory assessment/save/output failure, independent data outputs, completed artifacts and confirmed cancellation are truthful. Model-role/trial-evidence gaps reproduced RED/fixed. Independent review found unsafe model-copy references, malformed trials and truthy nonboolean cancellation;6 regression cases reproduce/fix those boundaries, including raw serializer-warning privacy. Refit-policy mutation caught1failure, restored/rechecked. Full suite19789 running; build/format/diff pass, one test import-layout lint finding queued for correction. T020 remains unchecked pending final checks and CLI slice.
- T020 coordinator review completion:805 full tests passed before final allowlist guard; review then reproduced a schema-valid unlisted failed trial. Shared configured-id guard fixes it,54 workflow cases pass; no further simplification justified beyond reusing that set. Artifact-role/trial-evidence validation prevents escaping core errors, serializer warnings cannot expose provider values. Test import layout corrected.7 local CLI contracts now reproduce unsupported-kind RED and will drive the immediately following runtime slice; final integrated full-suite recheck follows that implementation.
- T020 local runtime composition:7 CLI missing-kind RED cases now pass for naive/ARIMA with both returned-model policies, persisted exact results, collision-preserved artifacts, no unselected dependency queries, and invalid intent before reservation/source access. Provider preflight now returns the canonical selected capability tuple for exact runtime identity; its missing-return RED contract passes.89 affected workflow/execution/e2e cases pass; Ruff/format/build/diff pass. Independent runtime/CLI review clean; no useful simplification. Final integrated suite89888 running before task acceptance is marked.

- T020 completed:35 training/workflow contracts plus7 CLI cases;814 full-suite tests and Ruff/format/build/diff pass. Final coordinator/runtime independent reviews clean; all reproduced in-scope findings fixed, no further simplification justified.25 required tasks complete,61 remain plus optional T080. Next T023: trusted URI→immutable reference resolution, provider-based load/predict before data and inference outputs; then T024 recipe. No inference/other-profile/external-host completion claim.
- T023 URI-resolution prerequisite:7 missing-API RED contracts preceded approved bounded URI reads and local resolve→immutable checksum/version/producer reference.113 lifecycle cases pass, including actual naive/ARIMA native reload equivalence; outside-root mutation caught1failure, restored59green. Shared descriptor-root reader preserves nofollow/size/capability checks. Self/independent review found moved metadata snapshot MemoryErrors escaping;2RED regressions fixed controlled RESOURCE_LIMIT at context/reference/URI boundaries. Final independent review clean, no further simplification justified. Full suite running before checkpoint; inference provider/coordinator/CLI remain pending and T023 unchecked.
- T023 read-path follow-up: final self-audit reproduced one additional moved MemoryError edge at checksum calculation; focused regression is RED. Restore the encompassing resource-error boundary before checkpointing. Full suite27103 covers the preceding source snapshot; its result will not be claimed as verifying this final fix. No task completion claim.
- T023 URI-resolution slice complete:115 lifecycle cases/827 full tests, Ruff/format/build/diff pass. All moved memory-allocation failures, including hashing, normalize safely;4 RED memory regressions protect old/new boundaries. Final independent review clean; no further simplification justified. Next10 inference coordinator contracts are RED for the expected unsupported-kind/missing-provider paths; T023 stays unchecked until composition, real origin/no-fit and CLI evidence.
- T023 dependency-metadata refactor complete: existing CSV_READ/NAIVE_LAST dependency literals now share core PANDAS_LOCAL metadata;448 affected tests and Ruff/format/build/diff pass. Exact values and independent Pydantic dictionaries checked; independent review clean, no further simplification. Separate upcoming inference contracts remain RED (10 coordination,4 mandatory-load preflight,6 pure local-load validation), preserving a visible incomplete T023.
- T023 provider/coordinator WIP:10 missing-kind/provider RED cases,4 missing-load permission RED cases and6 missing-load-preflight RED cases preceded declared resolve/load/LoadedModel interfaces, backend-free local capability metadata and load-before-ingest coordination.142 affected checks pass. Ready resources preserve immutable resolution and failed dependencies; synchronous callback cancellation only reports stopped work between/after returned actions, with exactbool validation.
- T023 real inference integration: real naive/ARIMA CSV input initially failed because CSV metadata always declared nullable=True while stored forecast signature requires nonnull timestamps. Kept strict signature rejection tests unchanged; observed-nullability metadata regression reproduced RED/fixed in CSVReader (nonnull false, actualnull true).283 connected tests pass;2 real native workflows use actual artifact origin and patch native fit APIs to fail on any refit.15 coordinator boundary cases/106 targeted cases pass, including malformed refs/foreign predicted model/wrongengine/false-string cancellation. Model-identity guard mutation caught1failure, restored/rechecked. Ruff/format/build/diff pass; final full suite/review running. Inference CLI remains pending; T023 unchecked.
- T023 integration policy correction:855 full tests passed the earlier CSV-nullability experiment, but review reproduced equivalent ordinary Parquet inference failure. Replaced that experiment rather than weakening strict Predictor assertions or changing source-reader schema semantics. CSV code/tests restored to original; explicit LoadedModel.validate_features verifies bound batch column metadata/count/nonnull values and refines only returned dataset metadata to the stored signature, retaining the native handle/source identity and leaving the input unchanged.8 missing-API RED feature cases now pass;4 real CSV/ordinary nullable-Parquet x naive/ARIMA workflows pass.2 real evaluated/refit e2e workflows preserve each actual cutoff and patch fit to fail on any inference fitting.80 affected checks and Ruff/format/build/diff pass; final review/full-suite recheck running. T023/CLI remain incomplete.
- T023 inference provider/coordinator slice verified:864 full tests, Ruff/format/build/diff pass. Final independent review approves explicit feature refinement with source schemas and direct Predictor strictness preserved; no unresolved actionable findings or useful simplification.15 workflow/8 feature contracts and4 real model/format workflows plus2 evaluated/refit-origin e2e cases establish local no-fit behavior.8 next CLI/trust-argument contracts are RED for expected missing flags/kind/API; CLI slice follows immediately, T023 remains unchecked.
- T023 CLI WIP:8 missing-flags/kind/API RED cases now pass;15 training/inference CLI cases verify both native algorithms and evaluated/refit artifact origins, exact persisted results, default-denied trust, separate pickle permission and strict Python trust arguments before work. Local runtime imports the trainer only for train; infer selects the declared lifecycle. Full suite and final independent review running; Ruff/format/build/diff pass. T023 remains unchecked until final acceptance evidence is recorded; T024 recipe is next.
- T023 CLI review fix:872 full tests passed prior to final exit mapping; review reproduced policy rejection wrongly returning1.3 pure rejection RED cases fixed to2; mixed execution+rejection remains1. Tightened actual ARIMA permission test to==2;35 execution cases pass. Final independent review clean, no useful simplification. Integrated full-suite recheck now includes the next verified recipe slice before marking acceptance.
- T024 recipe WIP:2 missing-example RED tests preceded four explicit train/infer CSV/Parquet configs and bounded deterministic generator.4 recipe cases now pass: both return policies/format parity, exact28dates, independently recomputed baseline validation and saved test MAE, native manifest/trial evidence and actual chosen future origin. Generator CSV mode blocks optional backend imports; repeated invocation cannot replace any existing input. Candidate ledger ranking is documented as the saved leaderboard evidence; no extra output engine is invented. Ruff/format now include examples. Independent review clean; final integrated full suite/build running before acceptance/status updates.

- T023/T024/C09 completed:880 full tests in135.09s, Ruff/format (including examples), build and diff checks pass. Final CLI/recipe/feature-boundary reviews clean; all reproduced findings fixed, no further simplification justified.27 required tasks complete,59 remain plus optional T080. Next T025 failure/retry audit: independent review reproduced a real post-commit model cleanup error losing known artifact/receipt evidence despite a valid bundle; fix through a lifecycle-owned failure contract while keeping the run failed and unknown commits unclaimed. Other tasks/external checks remain in scope; no release completion claim.
- T025 publication-failure slice WIP:3 missing SaveFailure RED cases preceded lifecycle-owned receipt/reference contract and native store wrapping.2 missing artifact_writes RED core cases preserve separate optional failure receipts and reject success with unconfirmed artifacts.6 real evaluated/refit publication-fault RED cases now pass for before-publish/knowncommit/uncertain-link outcomes; known complete roles retained through typed trainer failures, uncertainty never creates a reference. Trainer-swallowed required publication error reproduced RED/fixed;137 affected tests and8 save-failure boundary cases pass. Commit/reference guard mutation caught2 failures, restored/rechecked. Ruff/format/build pass; review/full verification pending. T025 remains unchecked; general failure matrix/retry/cancellation acceptance follows.
- T025 publication review fixes:897 full tests passed the initial workflow-only slice, but independent review reproduced lost receipts/completed roles in direct trainer/refit calls and an over-restrictive generic commit-id/hash equality.2 direct and2 generic-identity RED cases fixed through shared core SaveFailure (lifecycle re-export) plus one AutoML publication-failure factory reused by assessment/refit/workflow; module dependency direction preserved. Generic IDs may be absent/version identifiers; local filesystem SHA validation stays local, with2 corrupt-receipt cases retaining receipts without claiming a usable model. Core reference optionality now distinguishes confirmed physical writes from validated model integrity; prior unrequested missing-reference restriction removed, strict unknown/memory/shape/destination/kind guards retained. Foreign-producing-run misclassification reproduced RED/fixed to OUTPUT_INCOMPLETE, without retaining invalid evidence.512 broad tests,3 direct cases and12 publication boundary cases pass; fresh unknown-reference guard mutation caught1 failure, restored/rechecked. Ruff/format/build/diff pass; final full suite/re-review running. T025 remains unchecked.
- T025 publication slice verified:904 full tests in157.08s and final independent review clean; direct and workflow surfaces share canonical failure construction, generic commit IDs remain independent of hashes and invalid foreign references are normalized safely. No useful further simplification.
- T025 final acceptance WIP: added six-position dependency failure matrix plus required-unsupported-tracking rejection (7 passing existing-behavior checks) and2 real retry cases (failed attempt remains reserved after source repair; unsupported append cannot touch prior ambiguous rows or read data). Native training preflight cancellation regression reproduced RED (raised TrainingFailure), fixed to return a terminal cancelled preflight stage only for a confirmed pure preflight stop with no business/trial/artifact evidence. Ordinary config/capability failures keep their rejection behavior. Final independent acceptance review clean; Ruff/format/build/diff pass. Integrated full suite running before task completion; general invocation signal/deadline ownership remains T031, real optional tracking integration remains T057.

- T025 completed:914 full tests in162.12s, Ruff/format/build/diff pass. Publication, direct APIs, commit identity, cancellation and retry findings reproduced/fixed and independently re-reviewed; no unresolved actionable findings or useful simplification.28 required tasks complete,58 remain plus optional T080. Next T026 safe structured events, then T027 clean full local profile install. No broader-profile/external-host/release completion claim.
- T026 provenance privacy slice WIP:2 sentinel RED cases preceded typed-after RunIdentity provenance redaction and instance revalidation, preserving strict unknown-object rejection. Review exposed a pre-existing canonical redactor bypass: masking query/fragment keys erased their sensitive meaning and leaked values.6 new RED regressions fixed classification using original keys and masking values when keys are opaque.355 core/lifecycle cases pass; masked-key guard mutation caught3 failures, restored/rechecked. Independent final review clean; no useful simplification. Ruff/format/build/diff pass; full suite running before checkpoint. Event emission/progress/CLI ledger and full T026 acceptance remain pending.
- T026 privacy prerequisite completed:923 full tests in154.00s,355 core/lifecycle cases and Ruff/format/build/diff pass. Final independent review clean; no further simplification justified. Provenance and canonical key-mask leakage fixed without weakening typed input rejection. Three operational questions recorded in docs/observability.md before event instrumentation. T026 remains unchecked; structured event model/emitter, orchestration/search hooks and CLI persistence are next.


## Implementation-first direction (2026-11-18)

User resumed coding and deferred separate review, review-driven fixes, and simplification until after implementation. Use Ponytail full and TDD with focused verification; repair failures needed for working implementations. Preserve acceptance criteria and distinguish implementation from verification. Review-only T033/T084 and final inventory audit T081 are deferred, not completed. Existing task evidence remains historical. No push, publishing, deployment, or remote provisioning authorized.

- [x] Reconcile current changes: T026 event primitive and diagnostic validation retained; 54 targeted tests pass.
- [ ] Finish T026 workflow/trial/output hooks, CLI persistence and redaction.
- [ ] Continue T027 onward in dependency order; continue independent coding when live evidence is unavailable.
- [ ] Full integrated verification after coding; separate review deferred by user.

- T026/T027 implemented and acceptance checks pass: 386 core/lifecycle, 83 workflow,16 search,44 event/training-CLI/clean-profile tests. Full pre-fix run had947passed/8failed/6errors from one alias-schema mismatch; regression fixed and all affected paths rechecked. Separate review deferred.30 required complete,56 remain; T029/T030 next, T028 container evidence independent after local install.

- T029/T030 implemented:65 focused checks, lint/format/build/diff pass; public HostContext+run accept mapping/spec/path, reuse CLI runtime, enforce policies before I/O and exclude caller sessions from metadata/workers.32 required complete,54 remain. T028 coding present but Docker daemon unavailable; no container evidence claim. Next T031 invocation signals/deadlines, then independent remaining coding; review-only milestones deferred.

- T031 implementation: 9 focused cancellation/deadline tests pass, including actual CLI SIGTERM, observed library worker PID, confirmed reaping and persisted exit130 result; expired/data/config timeouts and native preflight stops preserve zero business effects. Process inventory is unavailable in sandbox, so test observes actual Popen PID at the launch boundary instead of pgrep. Existing architecture tests caught eager root API imports; lazy exports restore both isolation checks (10 connected cases green). Limits shared in core; memory bounds explicitly reject rather than falsely claim enforcement. Full native suite33191 running before task status update. Separate review remains deferred.

- T032 coding checkpoint: user-launched nonroot Kubernetes manifest and persisted local/cluster data-output comparison implemented. It never submits workloads. Image/cluster/PVCs and actual result evidence unavailable; task remains unchecked. T034/T035 shared semantics/fixture tests now expose11RED cases: ten missing rename/filter/fill paths and one existing silent fractional-to-integer cast. Implement after T031 integrated snapshot finishes.

- T031 completed:970 native integrated tests pass in187.59s (unit/contract/e2e excluding explicitly selected external integration suites); build/lint/diff pass. New uncommitted processing RED fixtures are the next slice and were not part of that snapshot.33 required complete,53 remain; T028/T032 implementation examples present but live acceptance blocked. No review performed per implementation-first direction.

- T034/T035 completed: backend-neutral semantic fixtures/docs, actual pandas rename/filter/constant fill, strict params/type/null behavior and fractional-cast fix;11RED→54processing/89connected tests green. Build/lint/format/diff pass, no separate review.35required complete,51remain; T036 named joins/grouped aggregates next.

- T036 completed:18 relational contracts plus real named CSV join,156connected checks/build/lint/format/diff pass. Grouped sum/count/mean/min/max and two-named-input joins preserve null/duplicate/schema semantics; extra RED integer-rounding/preflight-name regressions fixed.36required complete,50remain. T037 causal features and T038 fold-fitted preprocessing next; native integrated recheck after next feature slice, separate review deferred.

- T037 implemented:14RED→14causal feature tests,86processing green; explicit grouped past-only lags/rolling, cutoff/history policy, order/types and no hidden sort/imputation.37required complete,49remain. NextT038 fold-fitted preprocessing; scikit-learn1.9.1 official docs consulted and pinned backend wheel preparation running. Separate review deferred.

- T038 implementation checkpoint:15 preprocessing cases and101processing checks pass; explicit sklearn1.9.1 pipeline mean/median/most-frequent imputation, standard scaling, one-hot error/ignore policies and variance selection are fold-local. Native sparse output preserved; owned serialization and distinct refit verified. New sklearn extra independently installed by standard pip from built wheel with constraints, pip check and isolated import pass. Native integrated suite45272 running. Polars2.1.0 available/version verified with official docs/PyPI, wheels installed;17 next-backend RED cases written, not part of running snapshot. No separate review.

- T038 completed:1040 native tests pass in189.14s,1external portability test deliberately deselected by native-suite command;15 focused preprocessing/101processing green, isolated standard-pip sklearn extra verified. Build/lint/format/diff pass.38required complete,48remain. NextT039 Polars row engine;17prewrittenRED cases remain uncommitted, external integrations still unverified, review-only work deferred.

- T039 completed:17initialRED→19shared row/isolation cases and122processing checks pass; actual Polars2.1.0/runtime32 operations, shared portable params and exact dependency hints. Fresh standard-pip base→polars extra install has no pandas/numpy/Arrow, pip check passes.39required complete,47remain. NextT040 relational operations and native Polars CSV/public factory composition; row support alone does not claim end-to-end local invocation. Last integrated native suite1040 predates this slice; full recheck after composition.

- T040 completed:10RED→14Polars relational cases and138processing tests pass, plus build/lint/format/diff. Shared boolean-number test2RED fixed in both engines.40required complete,46remain. Next required composition slice: native Polars CSV and normal config-driven Python/CLI engine selection; no pandas fallback. ThenT041/T042 DuckDB and remaining plan. Full native recheck after composition, separate review deferred.

- Polars composition WIP:6RED→native typed CSV read/write and public engine-selected data recipe green. Extended acceptance covers boolean/date/UTC roundtrip, null-token collisions, safe atomic destination collision, append preflight rejection and actual CLI with pandas/numpy/Arrow blocked. Shared CSV framing/options extracted unchanged (49existing CSV tests green). Native CSV/public factory binding now present; final focused/native checks running. Dedicated data-polars example and full dev extra setup documented. No separate review.

- Polars CSV/public invocation composition complete:198connected checks and1088native integrated tests pass in187.67s;1external portability case deselected. Build/lint/format/diff pass. Typed native CSV, explicit engine-only provider binding, safe receipts and actual CLI with pandas/numpy/Arrow unavailable verified. Separate data-polars example added; no model/Parquet/other-host Polars claim.40required tasks complete,46remain; T041/T042 DuckDB next, review deferred.

- T041 implementation:20initialRED→23native DuckDB row cases green;161processing checks plus build/lint/format/diff pass. Native2.0.0 materialize prevents source reexecution, quote boundaries preserve hostile names/values without DDL, source type lies reject, host connection/timezone untouched. Actual aware fetch exposed requiredpytz dependency; pinned2026.6 and compare UTCinstants (not session display text). Fresh standard-pip base/duckdb profile check35901 running. Relational/public I/O/ownership composition remains pending; last integrated native suite1088 predates DuckDB. Review deferred.

- T041 completed:23row/161processing checks and independent standard-pip base→DuckDB2.0.0+pytz2026.6 install pass; build/lint/format/diff green.41required complete,45remain. T042 has10prewrittenRED relational cases; native I/O/public-factory ownership follows. No separate review.

- T042 completed:10RED→15native relational cases/176processing tests pass; build/lint/format/diff green.42required complete,44remain. Next DuckDB native CSV/public runtime composition with explicit borrowed/owned session lifetime; owned in-memory session with external SQL access disabled was checked for timezone support. ThenT043/T044 Spark and other agreed coding tasks. No separate review.

- DuckDB invocation composition WIP:7initialRED→11CSV/runtime cases pass;219connected checks/build/lint/format/diff green. Native typed CSV and parameter-bound arrays, atomic receipts, UTC time handling, real CLI without dataframe libraries. Owned connection opens after preflight with native external access disabled and closes for success/failure/cancel; borrowed connection uses an owned duplicate cursor preserving parent pending results/settings. Actual SDKResourceInUse reproduction required this cursor isolation; cursor-local state is not inherited and actual timezone is recorded. Negative CLI engine fixture now uses unknown_engine because DuckDB is implemented (assertions retained). Integrated recheck follows.

- DuckDB composition complete:1137native tests pass in186.63s (1external portability case deselected),219connected checks and build/lint/format/diff pass. Native CSV/Python/CLI supports owned/borrowed resource scopes with confirmed own-session close on success/failure/cancel and preserved parent query/settings. Actual cursor timezone recorded; source arrays bind as parameters.42required tasks complete,44remain. NextT043/T044 Spark; no installed JVM discovered, official Java21/PySpark dependency preparation is next. Review deferred.

- T043 completed:24 real native Spark row tests pass in both development and clean standard-pip Spark-only profiles; exact pinned Python/Java/Spark versions and verified archive checksum recorded. Worker startup initially used unsupported systemPython3.9 despite SQLconf, fixed only the test-owned scoped PYSPARK_PYTHON environment.43required complete,43remain. T044 has12expected unsupported-operation RED checks (2rejection cases already pass); relational native operations next. Separate review remains deferred.

- T044 completed:41 real JVM checks pass (24rows/17relational), with explicit no-driver-collection guards for join/aggregate and ANSI-independent integer sum overflow. Build/lint/format/diff pass;539 connected regressions passed after row slice.44required complete,42remain. Independent Spark-only installed-wheel combined suite passes41tests in7.96s; T045 bounded local transfer next, unsupported distributed routes must reject before collection. No separate review.

- T045 primitive WIP:11missing-providerRED→11bounded local Polars→pandas checks and187processing checks pass. Requires explicit enabled route/positive limits and exact optionaldependencies; row count/nativebytes/Arrowlogicalbytes checked before pandas conversion, schemas/provenance retained and safe target-engine materialization event emitted. All distributed/unlisted routes reject before handle access. Payload bounds are not process-memory promises. Build/lint/format/diff pass. Workflow/output/provider composition remains pending; task not complete.

- T045 completed:15focused transfer/workflow checks pass in development and clean standard-pip transfer profile; actual example completes3listednaive/ARIMA trials.1152integrated native tests pass in191.10s (1external portability case deselected),41realSpark checks separately. Provider-owned transfer boundary and per-output writer selection preserve source engine, independent outputs and training identity.45required complete,41remain. NextT046classification:16expectedmissing-protocolRED checks prepared after integrated snapshot, not yet implemented; review-only milestones deferred.

- T046 protocol slice:16missing-moduleRED→16classification checks and31connected preprocessing checks pass. Explicit stratified holdout/seed/partitions, homogeneous discrete labels/class support, compatible configured candidates/metrics, validated probabilities and positive label, fold-only preprocessing/unseen validation categories implemented. Candidate/search/assessment/budget/lifecycle integration is nextT047/T048; T046 remains unchecked until its shared-result criterion is met. Full native1152 passed before this new slice, no review performed.

- T047 candidate slice:9missing-candidate/domainRED→11native classifier checks and55connected classifier/protocol/domain/install checks pass. Explicit prior DummyClassifier and lbfgs LogisticRegression fit only supplied rows, own fitted preprocessing/known class order/probabilities, strict finite parameters, no-fit pickle roundtrip/unseen categories, actual multiclass support and explicit convergence failure. Classification versioned domains now resolve offline without adding candidates; forecast task still cannot select classification algorithms. Lint/format/build/diff pass. Budgeted trial selection, shared TrainingResult publication and trusted public loading remain pending; T046/T047 unchecked.

- Classification config slice:6missing-field/helperRED→6config checks and200connected core/classification/domain/forecast checks pass. Core MLSpec now carries explicit preprocessing parameters; classification roles must exactly cover configuredfeatures without overriding them. Existing naive/ARIMA explicitly reject nonempty learned preprocessing rather than ignoring it. Lint/format/build/diff pass. Budgeted classifier search/publication follows; no review.

- Classification training slice:6missing-providerRED→6real bounded training checks pass;314connected AutoML unit/contract checks pass in97.27s, build/lint/format/diff green. Shared owned workers/budget/trial events, only-listed stable validation ranking, untouched test-label mutation oracle, assessed train+validation artifact and separate optional full-data refit verified. Nonconvergence can fail a trial; allfailed/cancel paths preserve known evidence and publish nothing. T046/T047 final task status waits on connected trusted-lifecycle/public workflow completion. New classifier loader tests expose4expected unsupported-formatRED cases (2root-denial cases already pass); they are outside the314snapshot. Review deferred.

- Classification lifecycle slice:4unsupported-formatRED→10native classifier load/trust/state cases pass;132connected lifecycle checks pass in6.28s. Approved roots and separate pickle permission are enforced before native loading, exact dependencies/model/parameter/fit-row/feature/class/preprocessing signatures checked, no-fit inference/unseen categories and corrupted fitted-state rejection verified. Initial loader expected ColumnTransformer directly; real failing roundtrip identified existing outer Pipeline shape, corrected concrete validation without weakening checks. Build/lint/format/diff pass. Config-driven public train/infer recipe is nextT048; final task completion statuses/full native recheck follow composition. No review.

- Classification probability mapping slice:2missing-metadataRED→52connected core/lifecycle checks pass. PipelinePayload now emits class_labels only when present, preserving existing forecast JSON; trained classification artifacts/results expose sorted labels for numbered probability columns, loaded predictor.classes returns the same mapping, and loader checks native agreement. Two config-driven recipe tests are RED at expected unselected-classification-provider preflight; factory binding next.

- T046/T047/T048 completed:1207integrated native tests pass in230.22s (1external portability case deselected),25clean sklearn-only installed-wheel checks pass (2Polars cases deselected for that profile), plus41separate realSpark checks fromT043/T044. CLI/Python classification and explicitPolars→pandas transfer cover both evaluated/refit policies, no-fit trusted inference and JSONclass/probability mapping. Build/lint/format/diff pass.48required complete,38remain. T049next:23missing-protocolRED→23newregression protocol checks pass; these new checks/module are independent of and outside the1207snapshot. Review milestones remain deferred by user direction.

- T049 protocol slice:23missing-moduleRED→23regression checks (45connected regression/classification/config checks) pass. Explicit random holdout fractions/seed and positional membership independent oftargetvalues, strict finite numeric labels/exactintrealrepresentation, MAE/MSE/RMSE/R2/MAPE checks and explicit undefinedmetric rejection implemented. This standalone new protocol does not yet select regression in public runtime; T049/T050 remain unchecked pending candidates/shared training/lifecycle. Build/lint/format/diff pass.

- T050 native candidate slice:9missing-model/domainRED→9native regression checks and70connected regression/classification/domain checks pass. Explicit mean DummyRegressor and lsqr Ridge reuse fold-fitted FeatureSpec preprocessing, strict finite/positive params, exact known signatures, no-fit owned serialization/unseen-category prediction and only-listed versioned domains. Build/lint/format/diff and base install isolation pass. No public regression trainer/loader claim yet; next reuse the verified supervised search/assessment lifecycle rather than duplicate it. T049/T050 remain incomplete.

- Shared supervised runner extraction:classification behavior moved unchanged tosupervised_training with a thin explicit ClassificationTrainer protocol binding, so regression can reuse the proven bounded orchestration. Existing split-mutation seam preserved;22real classification training/lifecycle/direct+transfer recipe checks pass in36.77s after the move. Build/lint/format/diff pass. No new model/task behavior claimed in this refactor; regression binding follows.

- Regression bounded training slice:5missing-providerRED→5regression training checks and23connected supervised training/classifier lifecycle checks pass in37.36s. Regression reuses the exact shared worker/budget/trial/publication loop with explicit task-specific fit/metric/prediction/persistence bindings. Untouched-test mutation leaves validation ranking unchanged; minimized MAE and maximized R2 directions, known-trial cancellation and evaluated/distinct full-data artifacts verified. Build/lint/format/diff pass. Trusted regression public loading and config/Python/CLI recipe remain; T049/T050 unchecked. No review.

- Regression lifecycle slice:4unsupported-formatRED→8real regressor load/trust/inconsistent-state cases pass;142connected lifecycle checks pass in8.98s. Exact pinned dependencies, approved roots, separate pickle permission, concrete model/parameter/fit-row/preprocessing/feature checks, no-fit native prediction/unseen categories and finite float output verified. Build/lint/format/diff pass. Four public pandas/Polars-transfer recipe cases are RED at expected missing regression factory binding; that binding follows.

- T049/T050 completed:1256native integrated checks pass in264.47s (1external portability case deselected);19independent standard-pip sklearn-only regression checks pass (2Polars cases deselected for that profile), plus8combinedclass/reg public native+transfer recipes green. Build/lint/format/diff pass.50required complete,36remain. T051 next:22missing-protocolRED→22initialclustering protocol cases pass;2additional external-label/finite-score cases12315 running. These unconnected clustering changes are outside1256snapshot. Review-only milestones remain deferred.

- T051 completed:24clustering protocol checks and63connected task-protocol checks pass. Explicit bounded internal/external holdouts, unique rowIDs, heldout metric semantics, groundtruth exclusion, degenerate/nonfinite guards and no silent sparse→dense conversion verified. Build/lint/format/diff pass; last nativeintegrated1256 predates this standalone protocol.51required complete,35remain. NextT052native KMeans, budgeted clustering-specific assessment/default selected evaluated model, distinct optional full-data artifact and identity-preserving public assignments/inference. Separate review/audit milestones deferred.

- T052 native KMeans slice:9missing-model/domainRED→13native candidate checks,24protocol checks and65connected domain/install checks pass. Native lloyd KMeans/fold-local preprocessing, versioned explicit cluster-count domains, rowID validation shared with holdout preparation, nonlearned identity/ordered assignments, exact owned serialization/no-fit prediction, invalidseed/params/policy and collapsedfit rejection verified. One upstream loky warning about unavailable physical-core discovery falls back to logical cores; no library global CPU override or warning suppression. Build/lint/format/diff pass. Bounded clustering assessment/publication, typed population evidence and public trusted inference remain pending; T052 unchecked.

- Clustering population-contract slice:1missing-fieldRED→5population contracts and109connected core/bundle checks pass. Assessment protocol/row_count/split_id are typed, all-or-none and omitted when absent, so legacy forecast/supervised JSON stays unchanged. Clustering score-population limits and null test_score semantics documented. Build/lint/format/diff pass. T052 bounded coordinator next.

- Shared publication helper extraction:the existing supervised immutable-result/save-failure helper now lives inautoml.base for reuse by clustering.11real classification/regression training/refit/cancellation checks pass in34.28s with unchanged publication behavior; build/lint/format/diff green.7new clustering coordinator checks are RED at expected missing module; coordinator follows. No review or unrelated simplification pass.

- T052 bounded coordinator slice:7missing-moduleRED→7clustering cases and18connected class/reg/cluster training checks pass in48.07s. Named internal/external holdout population, no fabricated test score, stable metric-direction selection, row-preserving evaluated assignments, optional separate full-data refit, 0fit accounting for data-incompatible k, known-trial cancellation and prefit assessment-size rejection verified. Build/lint/format/diff pass.3new trusted KMeans loading cases are RED at expected unsupported format; loader/public aliases+recipes remain.

- KMeans lifecycle slice:3unsupported-formatRED→6trusted load/identity/trust/inconsistent-state/population cases pass;148connected lifecycle checks pass in11.17s. No-fit assignments match evaluated evidence, rowIDs remain ordered/unique, concrete fitted state and seed/feature/preprocessing/population signatures checked after separate root/pickle approval. Build/lint/format/diff pass.2new clustering output-alias contracts are RED (3legacy aliases remain green); ml.assignments/public factory composition follows.

- Clustering output-alias slice:2unknown-aliasRED→5alias/preflight contracts and114connected core/workflow checks pass. Shared core training_output_name selects ml.assignments only for explicit clustering; old supervised/forecast test aliases unchanged. Config validation, target-engine preflight, coordinator retention and per-output transfer writers updated together. Build/lint/format/diff pass. Public clustering factory/recipe is the next slice; T052 remains incomplete.

- T052 completed:1320native integrated checks pass in295.41s (1external portability case deselected;1benign upstream loky CPU-discovery warning),21independent sklearn-only pip checks pass (2Polars cases deselected for that profile),4clustering native/transfer/default/refit recipes pass. RowID/assignment reproduction and no-fit immutable loading verified. Corrected authored YAML alias reuse and pytest basename collision without changing security policy/assertions. Build/lint/format/diff green.52required complete,34remain. NextT053 XGBoost3.2.0 wheel obtained; initial native import lackedOpenMP. Actual CPU/native 2-round fit now passes with command-scoped DYLD_LIBRARY_PATH pointing to the already installed pinned sklearn bundled libomp; no system install/global env changes. Framework XGBoost adapter is not implemented yet.

- Delta continuation (2026-11-30):4 native batch acceptance cases passed in11.71s. The next upsert RED run failed during JVM startup because the prior temporary JDK lost lib/jvm.cfg; no implementation result is inferred. Restoring the same official SHA-verified Temurin21 archive to a separate temporary directory, then repeat the RED run before adding upsert behavior. No live services were accessed.


## Coding completion checkpoint — 2026-12-01

- Source provenance/recovery, independent install locks/gates and public documentation/command coverage are committed locally.
- Final integrated command: `MPLCONFIGDIR=/private/tmp/gmldf-prophet-mpl DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs" .venv/bin/python -m pytest tests/unit tests/contract tests/e2e -m 'not integration' -q --tb=short`:1,787 passed,1 external gate deselected,26 upstream Prophet/Pandas deprecation warnings,434.86s.
- Independent offline installation matrix:21 passed in211.82s. SQL Server's absent native libodbc remains an explicit import blocker; no service capability was promoted.
- Documented Python/CLI data/train/infer checks:3 passed in8.66s. Local Markdown links resolve. Wheel/sdist build and Ruff checks pass.
- Initial final checkpoint: Docker daemon unavailable (resolved by the follow-up below); kubectl has no selected context. No live cloud/database/platform credentials or approved test resources are available. Public candidate statuses remain planned.
- Coding work executable with current access is finished.17 required acceptance tasks remain externally blocked;3 review milestones remain intentionally deferred. OptionalT080 is unrequested business-data assessment. No release-complete claim, push, deployment or publication.

## Docker follow-up — 2026-12-01

T028 is complete: Docker Desktop was installed but stopped; engine29.9.2 now runs. The unchanged local-daemon acceptance test builds and executes the installed package on Linux ARM64 with nonroot/read-only/network-disabled runtime and exact host-persisted outputs.1 passed in261.82s; image/runtime identity in docs/evidence/container-invocation.md. No production source changes or full-suite rerun were needed.20 required tasks remain:17 native/live acceptance gates and3 deferred reviews. Docker does not by itself satisfy managed cloud/database/Kubernetes evidence.

## README and end-to-end examples follow-up — 2026-12-01

User scope: explain the project/components/usage in the main README and provide complete runnable examples.

- [x] Detailed README: architecture, module responsibilities, install profiles, complete data YAML, ML settings, Python/CLI usage, result interpretation, host limits and troubleshooting.
- [x] Example catalog and fresh-workspace walkthrough: three native data engines plus classification/regression/clustering/forecasting train → saved artifact → trusted inference.
- [x] TDD: missing runner tests fail before implementation; unrelated-file copy regression fails before tightening the recipe allowlist. Final focused walkthrough checks:3 passed in14.52s; earlier connected documented-command checks:5 passed in23.92s.
- [x] New local documentation links resolve; complete README data YAML validates; Ruff lint/format and diff checks pass.
- [x] Final integrated suite:1,790 passed,1 external integration gate deselected,26 upstream Prophet/Pandas warnings in461.82s. The final allowlisted-copy regression was added after full-suite collection and passes in the3-test focused walkthrough run. Wheel/sdist build passes; no type checker is configured. Local commits:af44496 (runner/tests/guides),0c03cb1 (detailed README/support correction).

No production library API or cloud/platform support status changed. Existing task totals remain66/86; this documentation/example follow-up does not substitute for pending live gates or deferred reviews.
