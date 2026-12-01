# Databricks connector (planned)

The connector has explicit `external` and `native` modes. Neither mode is a
verified workspace profile yet. Public preflight rejects its planned capabilities;
low-level functions are available for controlled acceptance testing. Connector
access does not establish that the library runs in a Databricks host.

External mode uses `pip install 'gmldf[databricks]'` and a caller-approved SQL
warehouse. Example connection:

```yaml
connections:
  workspace:
    options:
      mode: external
      server_hostname: dbc-example.cloud.databricks.com
      http_path: /sql/1.0/warehouses/0123456789abcdef
    credential_refs:
      access_token: DATABRICKS_TEST_TOKEN
sources:
  - id: raw
    connector: databricks
    format: delta
    connection: workspace
    table: catalog.schema.items
    columns: {ID: int64, LABEL: string}
    options:
      version: 3
      max_rows: 10000
      max_bytes: 10485760
      batch_rows: 1000
      timeout_seconds: 30
      filters: {LABEL: approved}
```

The injected credential resolver supplies the token; config contains its reference.
Only three-part catalog/schema/table names and typed columns are accepted. Filters
are equalities with native bound parameters; no raw queries or inline parameter
fallback. The requested Delta version is mandatory. The SQL connector uses REST
explicitly, verified TLS, UTC/ANSI session settings, a finite statement/socket
 timeout, bounded SDK retry settings, and no cloud fetch or telemetry. The SDK may
retry a read request; the framework does not automatically retry a workflow.
Rows and logical decoded bytes are bounded before pandas construction. This is
not a bound on process memory, wire buffers or total wall time. Owned cursors and
connections close on success and failure. External writes are unsupported.

Native mode takes a caller-owned Spark session through
`HostContext(engine_session=session, session_engine="spark")`. The named connection
has only `mode: native` and `server_hostname`; credentials come from that session.
The workspace URL in the session must match. The library does not create a session,
change its configuration, stop it, discover notebook globals, or move business
rows to the driver. Install only extras compatible with the existing runtime;
the candidate Spark dependency profile currently uses PySpark 4.3.0, not a promise
that an arbitrary Databricks Runtime can accept that version.

Native sources declare `format: delta`, a three-part table, explicit columns and
`options: {version: 3}`. Supported logical types are int64, float64, string, boolean,
date and timestamp. Reads retain a lazy batch Spark DataFrame. Provenance records
the workspace/table URI, sampled Delta table ID, requested version and mode.
Operators must prevent concurrent table replacement while reading; historical
retention and permissions remain platform responsibilities.

Native outputs currently support `format: delta` with the default
`mode: error_if_exists`, no output options and a new three-part table. Schema and
session identity must match the opaque input frame. Append/overwrite/upsert are
rejected. Each write adds a private random commit marker with the per-write
`userMetadata` option. Metadata lookup matches that marker, rather than taking the
latest table version. The receipt contains the actual Delta table ID/version and
row count when the platform supplies that metric. Only metadata is collected.
An acknowledged write remains committed if later metadata lookup fails; a lost
write acknowledgement is unknown, with no automatic retry or cleanup of the table.

Current evidence: local typed SQL/native-frame contracts and SDK keyword checks.
No workspace, catalog, permission-denial, real write or runtime-install evidence is
available. The opt-in external acceptance tests require an approved existing
synthetic Delta table and separate denied identity. They fail when unconfigured;
collecting them does not certify compatibility. Native host evidence is tracked
separately in T073/T074.

Sources: [SQL connector](https://docs.databricks.com/aws/en/dev-tools/python-sql-connector),
[versioned tables](https://docs.databricks.com/aws/en/tables/history),
[per-write commit metadata](https://docs.databricks.com/aws/en/tables/operations/custom-metadata),
[history metrics](https://docs.databricks.com/gcp/en/tables/history-schema).
