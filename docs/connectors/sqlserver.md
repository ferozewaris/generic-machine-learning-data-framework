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
