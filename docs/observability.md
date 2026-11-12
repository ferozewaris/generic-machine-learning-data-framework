# Run observability

T026 is in progress. The signals are intended to answer three operational questions:

1. Which stage or trial is running, failed, cancelled, or skipped, and how long did it take?
2. Which outputs committed or remain uncertain, and what safe reason explains a failure?
3. Which run/attempt, config, code, environment and dataset version produced that outcome?

The caller chooses its telemetry sink. Stage/trial/output event emission and local
CLI event persistence are the next slices; existing coarse CLI progress is not the
completed event contract.

Provenance privacy is implemented first. `RunIdentity` validates metadata before
applying the shared bounded redactor to code-version and environment fields.
Credential URLs and sensitive keys are masked; copied model instances are
revalidated at manifest boundaries. Unknown metadata objects remain invalid and
are never stringified. If a key itself becomes opaque, its value is masked too.
These controls preserve ordinary version metadata while excluding credentials.
Raw records and native engine/model handles do not belong in telemetry.
