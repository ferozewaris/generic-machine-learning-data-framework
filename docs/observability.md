# Run observability

The signals answer three operational questions:

1. Which stage or trial is running, failed, cancelled, or skipped, and how long did it take?
2. Which outputs committed or remain uncertain, and what safe reason explains a failure?
3. Which run/attempt, config, code, environment and dataset version produced that outcome?

The caller chooses its telemetry sink. Local invocation also persists a correlated
JSON-lines ledger.

Provenance privacy is implemented first. `RunIdentity` validates metadata before
applying the shared bounded redactor to code-version and environment fields.
Credential URLs and sensitive keys are masked; copied model instances are
revalidated at manifest boundaries. Unknown metadata objects remain invalid and
are never stringified. If a key itself becomes opaque, its value is masked too.
These controls preserve ordinary version metadata while excluding credentials.
Raw records and native engine/model handles do not belong in telemetry.

## Event contract

The implemented `RunContext.event_recorder` accepts a synchronous callable receiving
an immutable, validated `RunEvent`. The workflow emits run/stage outcomes and output
commit states; the parent training process emits trial identity, algorithm, metric,
validation score and bounded progress. Terminal events include elapsed seconds;
event timestamps are UTC. Config digest, code/dependency versions, engine, runtime
profile and entry point accompany each event. Known source versions are SHA-256
fingerprints; `null` explicitly means unknown reproducibility.

Local Python/CLI invocation reserves `events.jsonl` with `identity.json` and
`result.json`. It writes and flushes each event before forwarding it to an optional
caller sink. CLI stderr contains those same JSON lines; stdout contains only the
result. An observer failure fails the run, preserves confirmed outputs/artifacts,
and stops dependent work. The broken sink is not retried, so its ledger may lack
a terminal event; consult `result.json`. The library never drives an async sink or
cancels a caller-owned asynchronous task. Supply a synchronous bridge if needed.

No data rows, model handles, credentials, arbitrary provider messages, or parameter
payloads are event fields. Unknown CLI arguments and invalid config keys are not
echoed into diagnostics. This is a library callback and local ledger, with no
collector, metrics server, hosted dashboard, or infrastructure provisioning.
