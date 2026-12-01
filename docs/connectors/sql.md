# Shared database contract

`data_io.sql` defines value binding, conservative identifiers, bounded reads and
transactional publication. Enterprise adapters are separate tasks; a passing
SQLite transaction contract does not certify SQL Server, Oracle, Snowflake or
Databricks.

`quote_identifier` accepts one to three ASCII identifier segments, starting with
a letter/underscore and containing letters, digits/underscores. It preserves case
and applies driver quotes and segment limits. Expressions, wildcard projections,
comments, delimiters and arbitrary executable SQL are not identifiers.
`select_equal` creates an explicit projection with equality/NULL predicates and
returns SQL separately from native scalar parameters. SQL Server/Databricks use
qmark parameters, Oracle numbered parameters and Snowflake positional parameters.
Values, including Unicode, never enter SQL text. Driver-specific query execution
and any deliberately supported raw read query require separate provider guards
and read-only identity; this helper is not an SQL sandbox or query parser.

`fetch_bounded` requires positive row/logical-byte bounds and explicit consistency.
It fetches bounded batches and preserves scalar values, including Decimal and
native date/time values. Logical bytes count UTF-8 scalar representations, raw
binary lengths and eight bytes each for row/cell framing; they are not a process
heap ceiling or wire-transfer guarantee. The driver must bound server/client
fetch buffers, request timeouts and cursor lifetime. A repeatable read requires a
provider-backed snapshot token; without that evidence declare `limited`. A token
alone does not create repeatability. The provider must hold the actual snapshot
for the entire fetch and close its cursor/transaction in all outcomes.

Publication uses a provider-owned `WriteTransaction`. Its atomic durable ledger
and business table changes share one database transaction. The adapter must:

- Reserve/lock a unique logical write key, serializing concurrent attempts.
- Compare the payload checksum, complete config digest, destination and mode.
  Reject changed reuse and incomplete/pending evidence; never infer success.
- Return the committed row count for an exact replay, without running the write.
- Record that count in the same transaction as business effects before commit.

The config digest must cover the resolved schema, SQL options and write semantics.
No in-memory retry cache satisfies this protocol. The provider supplies an
approved ledger location and validates destination permissions before beginning;
the shared code does not create a ledger or schema in a user's database.

`error_if_exists`, overwrite, append and upsert remain provider capabilities.
Default create must preserve existing tables. A provider may advertise overwrite
only when its DDL/data changes roll back together; implicit-commit DDL is not an
atomic replacement. Append/upsert require this proven durable key mechanism;
upsert additionally requires validated unique merge keys and deterministic input.
No database write mode is certified by the shared helper alone.

A confirmed commit returns `committed`. A precommit failure with successful
rollback is `not_committed`; uncertain commit acknowledgement or rollback is
`unknown`. All receipts prohibit automatic retries. An explicit later attempt
must reconcile through the durable ledger; it never blindly replays an append.
A duplicate's already-proven committed receipt is retained even if cleanup fails.
Caller-owned connections are not closed by this helper; adapters own lifecycle.
There is no cross-output transaction or exactly-once guarantee across systems.

Verification: `tests/contract/data_io/test_sql_contract.py` exercises real SQLite
commit/rollback and durable reconciliation after an injected lost acknowledgement,
plus quoting, parameter separation, Unicode/nulls, Decimal/timestamps, read bounds
and limited snapshot evidence. Enterprise driver/live gates remain outstanding.
