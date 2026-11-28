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
