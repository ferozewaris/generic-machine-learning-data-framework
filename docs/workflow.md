# Workflow coordination

`gmldf.workflow.runner.run(config, context, providers)` executes a validated `WorkflowSpec` with a caller-owned `RunContext` and `ProviderSet`. The runner supports local pandas `kind: data`, `kind: train` and `kind: infer` through supplied providers.

Construct providers explicitly in the execution environment:

```python
from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter
from gmldf.processing.pandas import PandasEngine
from gmldf.workflow.providers import ProviderSet
from gmldf.workflow.runner import run

providers = ProviderSet(
    readers={"csv": PandasCSVReader()},
    writers={"csv": PandasCSVWriter()},
    processing=PandasEngine(),
)
result = run(config, context, providers)
print(result.model_dump_json(indent=2))
```

Install `.[pandas]` for this provider combination. Context capability IDs must authorize the exact configured operations; an empty list denies work. `ProviderSet` snapshots reader/writer mappings and accepts an optional core `Policy`.

The runner revalidates configuration and checks all capabilities, policy, and provider-specific options before source reads. Provider `validate` / `validate_step` methods perform configuration checks without opening business paths. Dataset-dependent column/value checks occur during execution. Preflight rejection raises a safe core error; execution failures return a failed `RunResult` with safe errors.

Sources execute in configuration order, steps in dependency order, then outputs in configuration order. Failed dependencies skip their consumers; independent branches continue. Stage IDs use collection indices (`source_0`, `step_0`, `output_0`) even when execution order differs from configuration order. Provider results must preserve the requested dataset identity and engine. Coordination performs no engine conversion and imports only provider contracts; concrete model backends remain provider-owned.

Every output is mandatory. Success requires every stage and output to succeed. Completed receipts remain recorded when another output fails; outputs are independent commits. Both successful returns and `gmldf.data_io.base.WriteFailure` receipts must match the requested output ID and mode. An uncertain or uncommitted receipt makes the run fail. No automatic retry or resume occurs.

Direct workflow callers supply absolute paths, run identity, configuration digest and runtime metadata. [Local execution](local-execution.md) supplies config-relative path resolution, identity and exclusive run metadata. Stage progress events, cancellation/deadlines and recovery remain separate backlog tasks. Do not treat this runner as implementing those pending contracts.

Training requires an explicit `input_dataset` name and supplied `trainer` and
`lifecycle` providers. Canonical policy/capability checks and trainer/save intent
validation run before I/O validation and source access. The `training` stage runs
after preparation and receives the selected dataset and unchanged ML settings.
The lifecycle's declared save method is injected through the training context;
the caller's context is unchanged. Production has no fallback fake provider.

Successful training exposes `RunResult.training`, matching trial records, and
immutable evaluated/optional-refit references in `artifacts`. Prediction outputs
reference `ml.test_predictions`, retaining the evaluated model's untouched test
predictions even when the returned model is a full-data refit. The runner checks
metric/direction, listed algorithms, prediction engine and requested refit policy.
A success must reference artifacts actually returned by the supplied saver.

Training failures preserve known trial evidence and completed artifacts, while
skipping prediction outputs. Independent data outputs may still commit. A
provider's confirmed cancellation skips all remaining outputs; it never exports
partial training predictions as success. Lifecycle references and failure payloads
are schema-validated before retention, without exposing raw serializer diagnostics.
General process cancellation/deadlines and recovery remain separate backlog tasks.
Explicit cross-engine transfer is rejected until its runtime provider is implemented.

See [local training](training.md) for the concrete forecasting trainer. Local CLI
training composition uses these same providers; other engines/tasks retain their
full agreed scope in the backlog.

Inference requires `input_dataset`, `model.uri`, and a lifecycle provider. After
pure load/predict preflight, `model_resolve` pins an immutable reference once,
then `model_load` completes before source ingestion. Failure in either skips
source reads. The prediction stage verifies batch features and predicts without
fitting, exposing `ml.predictions` for outputs. `RunResult.artifacts` records the
chosen model's exact URI/version/checksum/producing run, including when later
prediction/output work fails. Inference has no training result or trials.

Forecast input rows explicitly supply the requested future dates/horizon. Dates
must start immediately after the chosen artifact's actual fit cutoff and follow
its stored frequency. A refitted artifact can have a different origin from the
evaluated artifact; inference never substitutes one for the other. Feature
validation refines only verified batch nullability; source schemas and native
values remain unchanged. See [model loading](model-loading.md).

Synchronous stage coordination observes a strict boolean cancellation callback
before/after actions; later work is skipped only when no action is still running.
This does not interrupt an in-progress synchronous provider call. General process
interrupt/resource ownership remains T031. CLI trust options are documented in
[local execution](local-execution.md).

A confirmed training-preflight cancellation returns a terminal cancelled result
with a `preflight` stage, after the trainer has stopped any owned probe work.
No business reads, trials or artifacts are claimed. Configuration/capability
rejections still raise before execution. Unsupported required tracking settings
are rejected; they are never silently treated as best-effort tracking. Actual
MLflow tracking integration remains a separate backlog capability.

Failed local attempts reserve their run IDs as well as successful attempts.
Repairing input data does not resume an earlier run. Unsupported append requests
reject during preflight and cannot append to a possibly committed destination.
Use provider receipts to distinguish confirmed commits and uncertainty; no
cross-output rollback or automatic retry is implied.
