# Oracle Thin coding profile

Install `gmldf[oracle]` for candidate Python bindings `oracledb==26.2.0` and the
pinned pandas/cryptography profile. The real SDK imports and connection-parameter
API checks run locally without Oracle Client libraries. No test database exists:
the user confirmed this. No Oracle server/authentication/TLS deployment is
certified; public capabilities remain **planned** and reject before credentials.

Use a table source with exact case-sensitive identifier/column spellings and
explicit logical column types. Values in `options.filters` become bound equality
or `IS NULL` predicates, never SQL text. Arbitrary `SourceSpec.query` SQL,
expressions, wildcard projection, database links and alternate transports are not
implemented. Source options require positive `max_rows`, `max_bytes` and
`consistency: limited`; optional `batch_rows` is capped at 10000 and
`timeout_seconds` defaults to 30. The timeout must fit the driver's unsigned
32-bit millisecond call timeout. Read bounds count logical scalar bytes, not
network transfer or process heap.

Connection options are `host`, `service_name`, optional integer `port` (2484 by
default), and exactly `username`/`password` credential references. Access resolves
those references through the host callback. The factory uses Thin mode only,
explicit TCPS, TLS 1.2 or newer, normal certificate-chain/hostname verification,
server DN matching and no connection retries. It sets finite TCP/call timeouts on
the owned connection. It never initializes Thick mode, modifies global driver
fetch defaults, configures a pool or installs a wallet. The operator supplies
trust/identity/server prerequisites; actual certificate/authentication failures
still need live verification. See the
[Oracle connection API](https://python-oracledb.readthedocs.io/en/stable/api_manual/module.html).

The reader starts `SET TRANSACTION READ ONLY`, disables row prefetch and bounds
the cursor array, then executes its table query with per-query `fetch_decimals=True`
and `fetch_lobs=True`. It preserves exact NUMBER decimals and checks int64 bounds
before converting integral NUMBERs. No float intermediary rounds decimals.
Metadata rejects unsupported types before fetching their values; LOB locators
are never read/materialized by this profile. The
[per-query fetch API](https://python-oracledb.readthedocs.io/en/stable/api_manual/cursor.html)
allows these choices without changing the host's defaults.

Supported native type pairs in this unverified coding profile are:

| Logical type | Oracle type |
| --- | --- |
| string | VARCHAR/NVARCHAR/CHAR/NCHAR |
| int64, decimal | NUMBER, with exact/in-range integral checks for int64 |
| float64 | BINARY_FLOAT/BINARY_DOUBLE |
| boolean | native SQL BOOLEAN where actually available |
| date | DATE with a midnight time component |
| timestamp | DATE, preserving its naive date/time to seconds |

Oracle TIMESTAMP/TIMESTAMP TZ types are deliberately unsupported here because
this profile has no verified guarantee of preserving their full precision and
timezone semantics in Python datetime values. A non-midnight DATE cannot silently
become a logical date. Empty frames retain declared types/nullability. More native
type pairs require their own implementation/evidence; this table is not a claim
that all server versions expose every listed type.

One read-only transaction gives local read consistency, but no actual SCN token
is recorded for reproducing a future read. Source metadata therefore explicitly
records `limited` and an unavailable version. A hash of that metadata is not a
content checksum or unique source version. Cursors/transactions/connections are
closed/rolled back after success, failure or cooperative cancellation. Timeouts
are per call, not a hard wall deadline.

`tests/contract/data_io/test_oracle_read.py` combines actual SDK parameter checks
with fake-cursor value/schema/resource contracts. The opt-in live gate
`tests/integration/data_io/test_oracle_read.py` requires
`GMLDF_TEST_ORACLE_APPROVED=1` and explicit host/service/table/secret environment
values named in that file. The operator provides an existing synthetic table with
`ID` NUMBER, `AMOUNT` NUMBER(30,5), `LABEL` NVARCHAR2 and `HAPPENED` DATE, containing
exactly the two synthetic rows asserted in the test. It only reads; it creates
no schema, table, identity or infrastructure. No live run was performed here.
Real server version, certificate/auth/schema cases and snapshot evidence remain
required for T066. Oracle append coding is described below; its live evidence remains unavailable.

## Planned DML-only result append

The first Oracle write coding profile supports explicit `mode: append` into an
existing operator-approved `OWNER.TABLE`. The default `error_if_exists` request,
overwrite and upsert reject during preflight. There is no implicit table creation,
replacement, truncate or merge fallback. Oracle
[commits DDL implicitly](https://docs.oracle.com/en/database/oracle/oracle-database/26/tdddg/data-definition-language-ddl-statements.html),
so no DDL is mixed into the claimed DML transaction.

Output options require a separate existing `ledger: OWNER.GMLDF_WRITES`, positive
`max_rows`/`max_bytes`, and optional finite `timeout_seconds`. The connection/TCPS
identity contract is the same as for reads. Target columns must exactly match the
prepared dataframe's names and order. The adapter inspects `ALL_TAB_COLUMNS` before
business insertion, rejects virtual/default-on-null columns, and preserves target
null constraints. Numeric target types need explicit NUMBER precision/scale with
`0 <= scale <= precision <= 38`; values must fit exactly. Unconstrained or negative
scale NUMBER types are outside this initial profile.

Unicode string targets use NVARCHAR2 with national-character binds and conservative
UTF-16-unit length bounds. Empty strings reject before access because Oracle
would otherwise store them as NULL. Float64 needs BINARY_DOUBLE; native booleans
need BOOLEAN where available. Logical dates/timestamps use DATE, so timestamps
with fractional seconds reject before connection. Binary, LOB, timezone and native
TIMESTAMP target types are unsupported here. No silent precision/encoding fallback
occurs. Profile prerequisites exclude active triggers, concurrent schema changes
and independently mutated ledgers; the library does not sandbox database logic.
The operator must validate those prerequisites before any profile is certified.

The operator supplies a durable ledger with exactly these case-sensitive column
names, a unique write key, no triggers/default transforms and no independent
writers. Example administrator-reviewed DDL (not executed by the library/session):

```sql
CREATE TABLE MY_OWNER.GMLDF_WRITES (
    WRITE_KEY VARCHAR2(300 BYTE) PRIMARY KEY,
    FINGERPRINT VARCHAR2(71 BYTE) NOT NULL,
    ROW_COUNT NUMBER(19,0) CHECK (ROW_COUNT >= 0)
);
```

The result schema and ledger are preexisting permissions/storage, not infrastructure
the library provisions. The logical key is `run_id:output_id`; its fingerprint
covers schema/values, config digest, destination and mode. A serializable
transaction reserves that unique key, checks the target metadata, inserts bound
rows with explicit native types, finalizes the ledger count and commits once.
A separate business cursor keeps its input-bind types from affecting ledger
statements. Duplicate committed keys reconcile the recorded count; changed or
incomplete keys reject. Concurrent reservation/serialization conflicts may fail
safely; no automatic retry is performed.

Known precommit failures roll back ledger and row effects; lost commit
acknowledgements remain `unknown`, and confirmed postcommit cleanup failures keep
the committed receipt. Safe typed error codes survive rollback. A ledger proves
the historical logical write, not that another actor has left the table unchanged.
All receipts prohibit automatic replay; a later attempt must explicitly reconcile.

`tests/contract/data_io/test_oracle_write.py` validates these local contracts with
fake cursors. Shared SQL tests separately exercise real SQLite rollback and
reconciliation; neither proves Oracle locking/transaction behavior.
`tests/integration/data_io/test_oracle_write.py` is an **unexecuted** opt-in live
gate requiring `GMLDF_TEST_ORACLE_WRITE_APPROVED=1`, host/service/identity settings,
and explicit `GMLDF_TEST_ORACLE_RESULT_TABLE`/`GMLDF_TEST_ORACLE_LEDGER`. The operator
provides an empty isolated result table with `ID NUMBER(19,0)` (unique),
`AMOUNT NUMBER(5,2)`, `LABEL NVARCHAR2(100)` and no generated/default-on-null columns
or triggers. It inserts unique synthetic ids, injects failure after a real commit,
reconciles without duplicate append, rejects changed reuse, and deletes only its
two ids and exact ledger key. It creates/drops no schema/table. No approved Oracle
account exists here; T067 and its public capability remain planned/incomplete.

Committed SQL receipts expose the durable ledger fingerprint through the existing
`commit_id` field; the identifier survives JSON round trips and exact replay.
