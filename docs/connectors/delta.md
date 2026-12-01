# Local Spark/Delta batch profile

Verified local data/IO profile: CPython3.11.18, PySpark4.2.0, Py4J0.10.9.9,
Delta Lake4.4.1, Temurin21.0.13.1+2, local POSIX filesystem on macOS arm64.
Install `gmldf[delta]` in a separate environment. This extra is distinct from
`gmldf[spark]`/`gmldf[spark_ml]`, which pin Spark4.3. Do not replace a host's
Spark installation implicitly. No cloud storage, Databricks, Spark Connect,
streaming, or distributed filesystem compatibility follows from local tests.
The normal public Python API supports config-driven data workflows in this exact
profile; other combinations fail preflight. Low-level acceptance functions also
require a caller-supplied session. Spark ML keeps its separate4.3 dependency
profile and is not enabled by selecting this4.2 Delta data profile.

The caller creates/configures the Spark session, including the Delta SQL extension
and catalog, Java, local network and jar dependencies. The library does not create or stop the SparkContext and never discovers
notebook globals. A merge creates a private child session as described below. The test fixture
shows an explicit test-owned setup; downloaded Maven jars are additional runtime
requirements beyond pip. The library does not configure Maven or download jars.

Sources use `connector: delta`, an absolute `file:///…` location, explicit columns
and `options: {version: 0}`. Named table/query/connection and symlink paths reject.
Logical int64/float64/string/boolean/date/timestamp map to native batch Spark
columns. No business rows are collected. Reads record the Delta table UUID and
requested version; operators retain history and prevent concurrent replacement.

Outputs default to `error_if_exists`, without options, and cannot replace an
existing destination. A unique per-write metadata marker identifies the actual
committed version. An acknowledged create stays committed even if metadata lookup
later fails. An unacknowledged create is unknown, with no automatic retry.

Explicit append/overwrite require these options:

```yaml
mode: append
options:
  expected_table_id: 12345678-1234-5678-1234-567812345678
  max_rows: 10000
  max_bytes: 10485760
```

The UUID binds the write to an existing table; schema changes are unsupported.
`overwrite` intentionally replaces the selected table's data. The UUID is not a
compare-and-swap version guard. Operators must coordinate competing writers and
exclude concurrent table replacement or maintenance that removes transaction
records. Tables with an explicit `delta.setTransactionRetentionDuration` are
rejected, because expiry would weaken duplicate protection.

Existing-table writes make an owned, bounded disk cache of at most max_rows+1
rows; overflow errors before mutation. Canonical row digests, schema, write mode,
options and config digest form the payload fingerprint. Only aggregate metadata
reaches the driver. The byte bound counts encoded row JSON, not peak process or
executor memory. Inputs must be deterministic and stable for the duration of the
write; this profile does not promise safe replay of arbitrary nondeterministic
Spark plans after executor/cache loss.

The run/output key becomes a native Delta transaction application ID with fixed
transaction version0. Exact replay reconciles matching history without writing.
Changed payload/config/key settings reject. Native transaction IDs also guard
an acknowledgement lost after commit. If required history is unavailable, the
receipt stays unknown and the framework fails; it does not invent success or
repeat blindly. Receipts remain `retry_safety: never`; recovery is explicit.
No background retry or cross-table transaction is implemented.

Upsert additionally requires `keys: [ID]` and `duplicate_keys: error`. Null or
duplicate keys in either source or target reject before merge. The native merge
updates matching rows and inserts unmatched rows; no deletes or schema evolution.
A private child session supplies per-merge metadata and transaction IDs without
mutating the caller's configuration. It shares the caller's SparkContext and is
never stopped. Committed row count comes from inserted+updated native metrics.
The receipt identifies one table UUID/version, not an atomic commit across outputs.

Evidence:25 built-wheel checks pass, including14 real local JVM/table tests,
10 offline option/host/engine checks and one base import check. The public workflow
executes all eight processing operations and verifies persisted values/runtime
identity. Details are recorded in tasks/todo.md.
Lost-ack tests inject an exception after a real native commit; they are not hard
process-kill or multi-machine durability evidence.

Sources: [official version compatibility](https://github.com/delta-io/delta/releases),
[Delta batch writes and idempotent transaction IDs](https://docs.delta.io/delta-batch/),
[merge semantics](https://docs.delta.io/delta-update/).
