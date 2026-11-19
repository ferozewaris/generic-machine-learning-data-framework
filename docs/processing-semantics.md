# Common transformation semantics

The engine in config is authoritative. Operations consume named datasets and
produce a new named dataset without mutating the source. Shared acceptance data
is in `tests/fixtures/processing/edge_cases.json`. Expected schemas retain declared
column order/types; nullability may conservatively remain nullable. Reject an
unsupported operation/type before publishing any dependent output.

| Operation | Contract |
|---|---|
| select | Preserve requested column order, duplicate rows, nulls and empty schemas. Duplicate requested names or missing columns reject. |
| rename | `columns: {old: new}`; preserve column positions/types and row order. Missing names or resulting duplicate columns reject. |
| cast | Explicit target types and date formats; no fractional-to-integer truncation, int64 overflow, hidden null creation or nonfinite numbers. Timezone conversion requires explicit UTC mode. |
| filter | `column`, `operator`, optional scalar/list `value`. Approved operators: eq/ne/lt/le/gt/ge/in/is_null/is_not_null. Null comparisons are unknown and excluded, including ne/in; explicit null predicates inspect nulls. Preserve input order. Numeric/string comparisons require matching values, with no boolean-number or string-number coercion. |
| fill | `values: {column: constant}` only, preserving native types/order. Reject missing names, null constants, type mismatch, numeric overflow and unsupported logical types. Learned imputation is a separate fold-fitted operation. |
| sort | Explicit keys/direction/null placement, including multi-column sorts. Local engines preserve tied input order; Spark input order is unspecified, so include deterministic tie-breaking keys when a total order is needed. No implicit sorting elsewhere. |
| join | Explicit named inputs/keys/type. Null keys never match. Duplicate keys multiply matches; they are not silently deduplicated. Output order is unspecified; fixture comparison treats rows as a multiset. Overlapping non-key names require explicit suffixes, with collisions rejected. |
| aggregate | Explicit groups/output names/functions. Null keys form a group; count counts nonnull values, sum of an all-null group is null. An empty grouped input produces no groups. Integer overflow rejects rather than wraps. Output order is unspecified. |

Common fixtures use nullable int64/float64/string plus explicit date/time casts.
A timestamp comparison/fill or exact decimal operation requires a separately
verified type contract; until implemented, reject it. Decimal keys or arithmetic
must never be approximated through binary floating point. Grouped decimal
precision/scale and overflow are declared per backend before support is advertised.
Empty data preserves an explicit schema; it does not infer types from no records.

Stateless operations never fit encoders/scalers or learn constants. Native handles
stay in the selected engine. No row-level backend expression, arbitrary callable,
Python import, SQL string or eval expression is a portable filter. Configured
unsupported choices fail; installed dependencies never select an engine for users.

Only passing real-provider fixtures establish parity. The relational cases specify
future provider acceptance and do not advertise currently unimplemented operations.

## Explicit training transfer

`ml.input_transfer` defaults to disabled. The first supported route is local
`polars` → `pandas`; it needs the `transfer` extra, explicitly enabled source and
target engines, and positive `max_rows` / `max_bytes`. All other routes reject
before accessing a handle. In particular, Spark/distributed input is never
collected by this route, including input with unknown size.

Limits use actual native frame height and Arrow logical buffer bytes (`nbytes`,
including validity/offset buffers), with a conservative native-size check before
Arrow export. Both limits must pass before constructing pandas data. `max_bytes`
is a transfer payload bound; it is not an operating-system process-memory limit
or a promise about peak memory during conversion. The source is already local.
Integer/null/timestamp types, column order and provenance survive the explicit
conversion. A successful `materialization` event records the target engine and
source-version digest without data rows. Unsupported decimals/types reject.
Native processing and outputs continue to use the configured engine; only the
configured ML input crosses this boundary.
