# Local CLI execution

Install the local optional profile (`python -m pip install '.[pandas]'`, or `'.[parquet]'` for Parquet, from this checkout), then invoke:

```sh
python -m gmldf run --config /path/to/workflow.yaml --profile local --run-id data_demo --output-dir runs
```

This executes data-only pandas CSV/Parquet and native Polars/DuckDB CSV workflows with approved row/relational operations, and local forecasting train/infer workflows with explicitly listed naive/ARIMA candidates. Training requires `input_dataset`, complete temporal split settings, an explicit metric and bounded tuning configuration. Install `.[arima]` when selecting ARIMA; the naive path uses `.[pandas]`. Unsupported engines, host profiles, connectors and workflow kinds reject before business data access. Engine selection comes only from config. The command uses the same workflow runner as Python coordination; `gmldf.execution.local.run_local(config_path, profile=..., run_id=..., output_dir=Path(...))` returns its `RunResult`.

Relative source/output locations, relative local `file:` URIs and relative `--output-dir` resolve against the config directory. Absolute paths remain absolute. The output directory holds a per-run subdirectory, so this command reserves `<config directory>/runs/data_demo/`. It writes `identity.json`, `events.jsonl` and `result.json` there using atomic no-replacement publication. Configured business outputs may not alias those reserved paths.

Run IDs use letters, digits, underscores and hyphens, starting with a letter. Any existing per-run directory/file, including a partial failed invocation, rejects reuse. Run-ID uniqueness is scoped to the selected output directory; there is no global registry. Choose a new ID for another invocation. No automatic retry/resume occurs, and this guard does not turn multiple business outputs into a transaction.

The identity contains an attempt ID, digest of the redacted resolved config, package version, Python/platform and selected provider dependency versions. Raw config/data and credentials are not written into metadata. A successful or failed workflow result is persisted and printed as JSON on stdout; correlated run/stage/trial/output JSON events go to stderr and the event ledger. Preflight or metadata-publication failure emits a safe error to stderr. Failed metadata publication can occur after business outputs committed; never retry blindly.

Exit codes: 0 success; 2 config/capability/policy rejection; 1 execution/output failure; 130 for a confirmed cancelled result. Training search, assessment and optional refit share the enforced T018 tuning budget. CLI SIGINT/SIGTERM request cooperative cancellation; owned isolated training workers are stopped and reaped before a cancelled result/exit130. Python callers supply a strict-bool `cancelled` callback and/or aware `deadline` through `HostContext`. Configured `execution.timeout_seconds` caps the invocation without extending an earlier caller deadline. Synchronous provider calls are checked before and after returning; these checks do not forcibly interrupt host-owned sessions or blocking external calls. A deadline is a failed RESOURCE_LIMIT result, not cancellation. Unenforced `execution.memory_bytes` rejects explicitly. Run-ID reuse remains prohibited; there is no automatic recovery.

Training uses the same command and returns core training/trial evidence plus
immutable model bundles under the reserved run folder. Test-prediction outputs
use `dataset: ml.test_predictions`. The default returned model is evaluated;
`ml.refit_on_all_data: true` returns a distinct refit while preserving the original
assessment and heldout predictions. Required output failure retains completed
models in the failed result and does not replace existing destinations. Only
selected capability dependencies enter runtime identity, so a naive run does not
require installed ARIMA packages. Inference uses an absolute bundle URI in `model.uri` and an explicit named
`input_dataset`; only the configured future feature rows are read.

```sh
python -m gmldf run --config /path/to/inference.yaml --run-id infer_demo --output-dir runs --trusted-artifact-root /approved/models
```

`--trusted-artifact-root` is repeatable and defaults to no approved model source.
Relative root paths resolve against the config directory. The output directory
does not grant read trust. ARIMA's executable serialization additionally requires
`--allow-pickle`; JSON naive loading does not. The Python helper takes
`trusted_artifact_roots=[Path("/approved/models")]` and `allow_pickle=True` when
explicitly authorized. A string standing in for a path sequence or boolean is
rejected before work. Native-format permission failures after resolution retain
the pinned model reference in the failed result; no prediction output is written.

Failed results containing only configuration, capability or policy rejections
return exit2, including a denied native-format permission discovered after model
resolution. A mixed result containing an execution/data/output/resource failure
returns1. The JSON result remains failed and preserves completed references and
receipts; an exit code alone is not proof that nothing committed.

Signals are scoped to CLI execution and prior handlers are restored afterward.
Python API invocation never replaces caller signal handlers. A stop during native
training preflight yields a persisted terminal preflight result before ingestion;
its event ledger can be empty because execution stages have not begun. No caller
session is stopped or reconfigured.
