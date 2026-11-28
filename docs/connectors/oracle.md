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
required for T066. Oracle writes remain separate unfinished work.
