# Python invocation

Install the extras for the configured providers, then call the same current-host
runtime used by the CLI:

```python
from pathlib import Path
from gmldf import HostContext, run

result = run(
    Path("examples/data-only/workflow.yaml"),
    context=HostContext(run_id="python_demo", output_dir=Path("runs")),
)
print(result.status)
```

`config` accepts a YAML file path (`str` or `Path`), a JSON-compatible mapping,
or a validated `WorkflowSpec`. File-relative locations resolve against the YAML
file directory. Mapping/spec locations resolve against `HostContext.base_dir`
(default: the caller's current directory). No YAML string parsing is implied.
With no context, the library generates a unique run ID and writes under `runs`.
Existing business destinations still follow explicit no-replacement semantics.

The returned `RunResult` is persisted in `<output_dir>/<run_id>/result.json` with
identity and structured event metadata. `event_recorder` is an optional synchronous
callable. `credential_resolver` resolves explicitly configured references lazily;
never embed credentials in config. `policy` reuses the existing local allowlist
contract; `allowed_capabilities=None` selects implemented provider permissions,
while an explicit sequence restricts them (an empty sequence denies all).

`deadline` is an aware UTC-compatible datetime and `cancelled` is a zero-argument
callback returning an exact bool. Training workers honor these fields with confirmed owned-process stop/reaping.
Other synchronous actions check before and after returning; a host-owned blocking
call is not forcibly interrupted. Configured execution timeout can shorten a
caller deadline. Unenforced process-wide memory limits reject explicitly. Unsupported
settings reject with safe structured errors before business access where possible.

The context can bind a caller's `engine_session` with an explicit matching
`session_engine`. Sessions and callbacks are process-local and excluded from
serialized `RunContext` metadata; the library does not stop, close, reconfigure,
or infer an engine from them. The currently implemented pandas provider has no
session API and rejects an injected session. DuckDB uses a scoped duplicate cursor sharing the supplied database; its parent
connection/settings/pending results survive. Cursor-local state is independent
and the actual execution timezone is recorded. With no supplied DuckDB session,
an owned in-memory connection is opened after preflight and closed after the run.
Spark reuse remains subject to its provider/host evidence.

For inference, supply approved `trusted_artifact_roots` as paths. Executable ARIMA
serialization also requires `allow_pickle=True`; the output directory does not
imply trust. Training/inference otherwise use the same explicit config, candidates,
metric, budgets and outputs as the CLI. Config/capability/policy preflight failures
raise canonical exceptions; execution failures return a failed result retaining
confirmed evidence. Inspect partial receipts before any manual retry.

There is no submit, platform job-status, remote cancellation, provisioning,
registry publishing, deployment, or model-serving API.


For explicit cross-engine training, install `gmldf[transfer]` (plus the selected
model extra) and use
[`examples/forecasting/workflow-polars-transfer.yaml`](../examples/forecasting/workflow-polars-transfer.yaml).
It keeps ingestion and configured steps in Polars and materializes only the
bounded ML input into pandas. The Python and CLI entry points share this behavior.
Prediction outputs use the declared training engine's writer; ordinary source or
processing outputs keep their original writer. A failed transfer skips dependent
training/predictions while independent data outputs may commit as usual.
