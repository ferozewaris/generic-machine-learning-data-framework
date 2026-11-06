# Local training budgets and workers

The local primitives are verified on CPython3.11.18/macOS arm64. Search, native
test assessment and optional full-data refit share the worker/budget path. CLI
training integration remains T020.

`TrainingBudget(context, timeout_seconds)` captures a positive finite relative
budget using a monotonic clock. An earlier `RunContext.deadline` shortens that
budget. Callers reuse the same object across phases. `check()` raises
`TrainingStopped` with reason `deadline` or `cancelled`; a cancellation callback
must return a boolean. Callback failures become safe fatal execution errors.
A supplied test clock can verify exact expiry without sleeping. Search, assessment and refit validate
that a supplied budget belongs to the same context object and was created with a
relative allowance no greater than its configured timeout. Incompatible reuse
rejects; checking the binding preserves consumed time.

`require_worker_support(budget)` probes an isolated interpreter's worker import
and process availability before business data access. The current mode requires
POSIX process groups and an ordinary Python interpreter. Unsupported modes fail
with `CAPABILITY_UNSUPPORTED`; other host profiles remain unverified.

`run_in_worker(function, *args, budget=budget, **kwargs)` is an internal executor
for library-owned candidate/assessment/refit code. It uses the caller's installed
interpreter with `-I`, starts a new session, and polls budget/cancellation while
waiting. Native stdout/stderr are discarded. The same budget includes worker
startup and IPC processing; success is checked again after result loading.

Stop handling sends SIGTERM to the owned process group, allows a short grace,
then sends SIGKILL to surviving members. It confirms group disappearance and
reaps the leader before reporting a stopped worker. A permission-denied
zero-signal existence probe keeps the group unconfirmed and uses the existing
bounded wait; it never establishes disappearance. Permission errors sending
SIGTERM/SIGKILL remain fatal. This distinction follows the [Apple kill(2) semantics](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/kill.2.html). Descendants are cleaned even
when the leader exits normally or abruptly. Failure to confirm group termination
raises a resource error and does not report confirmed cancellation. Supported
jobs stay in their assigned process group; providers that detach work need a
separately verified termination contract.

The implementation follows the standard-library [subprocess API](https://docs.python.org/3.11/library/subprocess.html).
Process creation and OS scheduling can delay observing expiry; cleanup has a
bounded grace/kill wait. The library cannot promise a real-time return precisely
at the configured instant.

IPC uses an exclusive temporary directory with mode0700 and files with mode0600,
removed on handled completion/failure/stop. Pickle carries only private
library-created jobs/results, including the opaque fitted native handle. Public
model loading and its trust controls remain T022. Worker code runs with the
caller's OS permissions. Parent crash recovery remains later work.

Executed tests cover real blocked workers, callback cancellation, exact controlled
expiry, SIGTERM resistance, descendants surviving leader exit, safe native
failures/output suppression, cleanup, unsupported modes, and actual fitted ARIMA
state transferred back and used for forecasting. Assessment tests also stop and
reap a real running worker after search has consumed part of the same budget.

```sh
.venv/bin/python -m pytest tests/unit/automl/test_limits.py tests/integration/automl/test_worker_stop.py -q
```

Assessment snapshots serialization and evidence under the owned-worker budget.
Publication uses the same bound budget, verifies a fresh prediction snapshot,
and checks again after the saver returns. A completed artifact remains available
in `TrainingStopped.evaluated_result` after late expiry/cancellation or in
`TrainingFailed.evaluated_result` after a fatal monitor error. Optional full-data
refit uses the same budget, preserves earlier evaluated artifacts on failure, and
retains a completed refit artifact after a late stop. CLI cancellation remains
pending T031. See [refit semantics](refit.md).
