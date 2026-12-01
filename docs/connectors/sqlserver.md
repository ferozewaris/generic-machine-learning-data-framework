# SQL Server coding profile

`gmldf[sqlserver]` contains candidate Python bindings (`pyodbc==5.5.0`) and pandas.
It does not install a native ODBC driver manager or Microsoft's ODBC Driver 18.
This checkout's Python wheel installed, but importing the binding failed because
the native runtime is unavailable. No test database exists: the user confirmed
that explicitly. No SQL Server version, native driver build or authentication
profile is certified; public capabilities remain **planned** and reject work
before credential access. Package installation alone does not verify this task.

The implemented read path accepts an explicit table, a named connection and
explicit columns of `string`, `int64`, `float64`, `boolean`, `decimal`, `date` or
`timestamp`. It preserves native decimals and naive timestamps, rejects lossy
string/numeric coercions, retains nullable typed empty frames and records limited
snapshot reproducibility. Offset-aware timestamps are outside this initial typed
profile. No repeatable snapshot or unique source version is invented.

Connection options are `server` (a hostname/IP without connection-string syntax),
`database`, and optional integer `port` (default 1433). Credential references must
be exactly `username` and `password`, resolved through the host callback at access
time. The connection uses `Encrypt=yes;TrustServerCertificate=no`, escaped ODBC
field values, read-only access intent, finite login/query timeouts and explicit
rollback/close. Timeout granularity is whole seconds and driver-controlled; this
is not a hard wall deadline. The host must provide a genuinely read-only database
identity: ODBC read-only intent is not a substitute for database permissions.
No global pooling, environment, trust store or SDK settings are changed.

Source options require `max_rows`, `max_bytes` and `consistency: limited`.
Optional `batch_rows` is capped at 10000, `timeout_seconds` defaults to 30, and
`filters` contains column/value equality predicates. NULL filters use `IS NULL`.
Values are bound separately from validated/quoted identifiers. This implements
parameterized table queries; arbitrary `SourceSpec.query` SQL, expressions,
projection wildcards and multiple statements are rejected. Read bounds count
logical scalar bytes, not wire traffic or process heap. Cancellation is checked
between fetch batches and returns only after owned resources are cleaned up.

The [pyodbc interface](https://github.com/mkleehammer/pyodbc/blob/master/src/pyodbc.pyi)
describes connection/read-only/timeouts; Microsoft documents the
[ODBC encryption settings](https://learn.microsoft.com/en-us/sql/connect/odbc/using-azure-active-directory?view=sql-server-ver17).
The configured certificate validation must actually pass on the eventual host;
there is no switch that silently trusts an unverified certificate.

`tests/contract/data_io/test_sqlserver_read.py` uses a DB-API fake to prove local
binding/typing/cleanup semantics. It does not test a real ODBC driver or database.
`tests/integration/data_io/test_sqlserver_read.py` requires explicit
`GMLDF_TEST_SQLSERVER_APPROVED=1`, host/database/table settings and username/password
secret environment values named in that file. The operator supplies an isolated
existing table with columns `id` bigint, `amount` decimal, `label` Unicode text and
exact synthetic rows `(1,123.450,'λ')`, `(2,NULL,'empty')`. The test only reads it;
it creates no schema, table, user or infrastructure. Do not execute without
approval. Live auth/schema/error/certificate evidence is also needed before
certifying T064. Writes and raw SQL remain separate unfinished work.

## Planned new-table result publication

The writer implements only `error_if_exists` creation in this initial SQL Server
coding profile. Append, overwrite and upsert reject during preflight; no generic
merge syntax or replacement fallback is assumed. An existing result table is
never dropped, truncated or deleted. The writer creates the explicitly named
`schema.table` in its database transaction and inserts validated bound rows.
It does not create a database, schema, identity or ledger.

Outputs require `ledger: audit.gmldf_writes` (an example operator-owned table name),
positive `max_rows`/`max_bytes`, and optional finite `timeout_seconds`. Decimal
columns also require `decimals.COLUMN.precision` and `.scale`, bounded to SQL
Server's 38 digits; values that cannot fit exactly reject before connection.
Native nanosecond timestamps that cannot fit `DATETIME2(6)` similarly reject.
Other supported logical types map to `NVARCHAR(MAX)`, `BIGINT`,
`FLOAT(53)`, `BIT` and `DATE`, retaining declared nullability and rejecting nulls in nonnullable columns. Binary columns and timezone-aware timestamp storage
are not implemented. The result table and ledger must be distinct qualified
names within the configured database.

The host must separately approve and supply a ledger with a unique binary key,
no triggers or independent mutations, and these exact columns. Example DDL for
an administrator to review in an isolated authorized database (not run by the
library or this session):

```sql
CREATE TABLE audit.gmldf_writes (
    write_key NVARCHAR(300) COLLATE Latin1_General_100_BIN2 NOT NULL PRIMARY KEY,
    fingerprint VARCHAR(71) NOT NULL,
    row_count BIGINT NULL CHECK (row_count >= 0)
);
```

The ledger key is `run_id:output_id`; the fingerprint includes the canonical
schema/value checksum, full config digest, destination and mode. The adapter
uses serializable transactions and update/key-range locks on that unique key.
Ledger reservation/finalization and result table effects share one manual-commit
ODBC connection. An exact later attempt reconciles the recorded committed count;
changed payload/config reuse rejects. A ledger proves the historical write, not
that another actor has left the mutable table unchanged afterward. All receipts
still disable automatic retry. Unknown commit acknowledgements remain unknown
until explicitly reconciled; confirmed postcommit cleanup errors preserve the
committed receipt. See [shared SQL guarantees](sql.md).

`tests/integration/data_io/test_sqlserver_write.py` is a separate **unexecuted**
opt-in gate. It needs `GMLDF_TEST_SQLSERVER_WRITE_APPROVED=1`, the existing host,
database and secret identity settings from the read gate, plus an explicitly
approved `GMLDF_TEST_SQLSERVER_RESULT_SCHEMA` and existing
`GMLDF_TEST_SQLSERVER_LEDGER`. It creates/drops only its UUID result table and
removes only its exact ledger key. It injects an error after an actual commit,
reconciles the same write, rejects changed reuse and reads back preserved rows.
Do not run it without explicit authorization for that isolated schema/ledger.
Real SQL Server transactional DDL/locking/certificate/auth evidence remains
unavailable; T065 and its public capability are not marked verified.

Committed SQL receipts expose the durable ledger fingerprint through the existing
`commit_id` field; the identifier survives JSON round trips and exact replay.
