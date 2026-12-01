# Snowflake connector (planned)

Install `gmldf[snowflake]` for the candidate external OAuth profile. No real
account or warehouse compatibility is verified. Public preflight rejects the
planned capability until account evidence exists; low-level APIs support
controlled acceptance testing. Reading externally does not mean the framework
executed within Snowflake.

```yaml
connections:
  warehouse:
    options:
      mode: external
      account: organization-account
      warehouse: TEST_WH
      role: TEST_ROLE
    credential_refs: {username: SNOWFLAKE_USER, token: SNOWFLAKE_OAUTH_TOKEN}
sources:
  - id: raw
    connector: snowflake
    connection: warehouse
    table: DB.PUBLIC.ITEMS
    columns: {ID: int64, AMOUNT: decimal, LABEL: string, HAPPENED: timestamp}
    options:
      max_rows: 10000
      max_bytes: 10485760
      batch_rows: 1000
      timeout_seconds: 30
      filters: {LABEL: approved}
```

The caller supplies the credential resolver. Only organization/account identifiers
in the documented shape, a named warehouse/role and a three-part table are
accepted. SQL identifiers are quoted exactly, including case. Raw queries,
custom endpoints and automatic native/external fallback are unsupported.

Equality filters use server-side qmark binding, without changing the SDK's global
parameter style. One SELECT adds a typed row limit of max_rows + 1 so overflow is
an error, not silent truncation. Explicit row and logical decoded-byte limits
apply before pandas construction. They do not bound wire buffers or peak heap.
The SDK's prefetch pool is limited to one thread and a finite buffer budget.
Login, query, request, connect and attempt timeouts are finite; retry attempts are
one. Temporary credential storage, session keepalive, query-context caching and
out-of-band telemetry are disabled per connection. TLS verification is enabled.
Owned cursors/connections close on all outcomes; no caller session is reused.

Types supported by this profile: integral NUMBER to int64, exact NUMBER to
Decimal, REAL to float64, TEXT, BOOLEAN, DATE and TIMESTAMP_NTZ with declared
precision no greater than microseconds. Zoned, ambiguous or finer timestamps and
unsupported types reject before row fetching. No silent timezone conversion or
precision truncation. Empty results still validate native metadata.

Provenance identifies the external account/table URI and exact query UUID with
`consistency: statement`. It does not claim a repeatable time-travel snapshot or
that a later read returns the same data. No table version is fabricated.

The candidate SDK 5.2.0 requires protobuf < 7. GCS and Snowflake extras share the
compatible protobuf 6.33.6 pin; installing both must pass dependency checks.
No account was contacted while resolving this profile.

Opt-in acceptance tests require `GMLDF_TEST_SNOWFLAKE_APPROVED=1`, an approved
existing synthetic table, warehouse/role/account/user and OAuth token. A separate
denied token exercises permission failure. They fail when unconfigured rather
than reporting a successful skipped integration. No host/runtime execution
support follows from these connector tests.

Sources: [Python API and native parameter binding](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-api),
[connector 5.x timeouts](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-upgrade),
[SDK releases](https://docs.snowflake.com/en/release-notes/clients-drivers/python-connector-2026).

## Candidate table publication

Outputs support only the default `error_if_exists` mode, an explicit three-part
new table and no format/location. Options require `max_rows` (at most10000),
`max_bytes` (at most1MiB), optional whole-second finite `timeout_seconds`, and an
exact `decimals` mapping for every Decimal column, for example
`{AMOUNT: {precision: 10, scale: 2}}`. Nullability, decimal capacity, timestamp
microsecond precision and logical values are checked before opening the client.
At most16384 scalar bindings and1MiB of generated SQL are accepted.

Publication uses one `CREATE TABLE … AS SELECT` statement with native bound
VALUES and explicit casts. Empty results use a typed zero-row SELECT. There is
no executemany, automatic stage upload, implicit staging table, destructive
replacement or fake rollback of DDL. Snowflake executes CTAS in its own
transaction. The profile assumes no concurrent replacement of the destination.
Append/overwrite/upsert are unsupported and reject before identity resolution.

An acknowledged CREATE is committed, even if later query-ID/metrics retrieval or
cleanup fails. The durable query UUID is the receipt `commit_id`; row count is
recorded only when native CTAS statistics provide the expected count. A lost
acknowledgement is unknown and never retry-safe. Retrying creation cannot append
duplicate rows because there is no `IF NOT EXISTS` or `OR REPLACE`; an existing
name fails, with no claim that it proves who created that table. No reconciliation
or automatic deletion is attempted. Local mocks do not verify server CTAS/binding
semantics: the opt-in live write harness must pass before public verification.

Sources: [CTAS](https://docs.snowflake.com/en/sql-reference/sql/create-table),
[transaction boundaries](https://docs.snowflake.com/en/sql-reference/transactions),
[bind variable limits](https://docs.snowflake.com/en/sql-reference/bind-variables).

## Candidate service identity inside Snowflake

Explicit `mode: native` supports the SQL connector from an existing Snowpark
Container Services process. It still uses the configured pandas processing engine
and a new SQL connection; it does not convert Snowpark objects or claim warehouse
execution. Connection options require `account`, `server_hostname`, `warehouse`
and `role`, with only a `token` credential reference. No username/password,
external-browser login or endpoint fallback is used.

Before resolving the token, the configured account/hostname must exactly match
platform-provided SNOWFLAKE_ACCOUNT/SNOWFLAKE_HOST. Only the Snowflake public
hostname suffix is supported by this candidate profile. The caller's resolver
reads the platform-mounted, rotating service token on each access. Environment
matching is a guard, not cryptographic host attestation; an actual host test is
required. Both native and external profiles remain planned until their live gates
pass. Existing capability IDs with an `_external` suffix are retained for API
compatibility; they identify the SQL/pandas provider and do not attest execution
location. Source provenance records the explicitly selected connection mode.

See [Snowflake service SQL identity](https://docs.snowflake.com/en/developer-guide/snowpark-container-services/spcs-execute-sql).
