# Initial pandas operations

`gmldf.processing.pandas.PandasEngine.transform(dataset, steps, context)` applies a sequence of named single-input operations to a native pandas dataset. It returns a new `DatasetRef` and does not mutate the input frame. This is the initial select/cast/sort slice; other operations, engines, joins and learned preprocessing remain separate tasks.

The verified local environment is the same pinned `pandas` optional profile as the [CSV reader](data-io.md). Context must allow each requested `pandas_select`, `pandas_cast`, or `pandas_sort` capability id. All steps are checked for capability, input names and parameter shapes before any transformation runs. No engine conversion, arbitrary expression, Python import path or algorithm discovery is performed.

```yaml
steps:
  - id: selected
    operation: select
    inputs: [raw]
    params:
      columns: [amount, day]
  - id: typed
    operation: cast
    inputs: [selected]
    params:
      columns:
        amount: float64
        day: timestamp
      date_formats:
        day: '%Y-%m-%d'
  - id: ordered
    operation: sort
    inputs: [typed]
    params:
      by: [day, amount]
      ascending: [true, false]
      nulls: last
```

- `select`: nonempty unique column list; retain that column order and current row order. Unknown columns fail.
- `cast`: nonempty column→type mapping. Initial targets are `string`, nullable `int64`/`float64`, `date`, and `timestamp`. Integer casts reject fractional values and overflow. Numeric casts reject non-finite values. Existing nulls are preserved; invalid values fail instead of coercing to null. Boolean/decimal cast targets are not yet supported; existing values can be selected/sorted.
- Temporal casts require a `date_formats` entry for each temporal target and no unrelated format entries. Parsing uses exact formats. `utc: true` explicitly normalizes timezone offsets to UTC; otherwise native parsed timezone behavior is retained. A `date` target rejects non-midnight time rather than discarding it. Undeclared textual empty/`NaT` values cannot become nulls.
- `sort`: nonempty unique `by` keys, `ascending` boolean or one boolean per key (default true), `nulls: first|last` (default last). Equal keys retain input order. Sorts use native values; lexical text does not become numeric unless explicitly cast first.

Each step's single `inputs` name must equal the current dataset id; the output id becomes the step id. A workflow can later call this boundary per graph node. An empty frame retains the requested schema. Derived references preserve source provenance metadata and update row count/column types; they do not establish a snapshot guarantee.

Unknown operations or mismatched engines reject as unsupported. A missing/non-pandas handle rejects as invalid data. Parameter shape errors are config errors; missing columns, invalid casts or unsupported native comparisons are controlled data errors. Public errors do not contain data values or raw internal exceptions.


## Additional pandas operations

The local pandas provider also supports approved rename/filter/constant-fill,
named joins and grouped aggregates. Full semantics and shared edge fixtures are
in [processing semantics](processing-semantics.md). All operations preserve input
frames. Unsupported types, collisions and overflow fail before dependent outputs.

```yaml
steps:
  - id: renamed
    operation: rename
    inputs: [raw]
    params: {columns: {old_name: value}}
  - id: positive
    operation: filter
    inputs: [renamed]
    params: {column: value, operator: gt, value: 0}
  - id: filled
    operation: fill
    inputs: [positive]
    params: {values: {category: unknown}}
  - id: joined
    operation: join
    inputs: [filled, lookup]
    params: {keys: [key], how: left, suffixes: [_left, _right]}
  - id: totals
    operation: aggregate
    inputs: [joined]
    params:
      by: [category]
      aggregations:
        total: {column: value, function: sum}
        observations: {column: value, function: count}
```

For direct provider calls, a join takes a mapping of its two explicit input names
to `DatasetRef` objects and exactly one join step. The workflow passes that mapping
automatically; ordinary steps retain the single-dataset transform contract. Grouped
sum/count/mean/min/max support documented string/int64/float64 pairs. Join keys
currently support matching string/int64/float64 types; timestamp/decimal join keys
reject. Exact decimal aggregation is unverified and rejects. Null keys never
match, including outer joins; overlaps require explicit collision-free suffixes.
Integer columns use nullable storage before merge to prevent floating-point
rounding when unmatched rows introduce nulls. Output order for joins/groups is
unspecified; add an explicit sort when needed.

## Causal forecasting features

`forecast_features` is a stateless pandas data-preparation step. Example params:

```yaml
time_column: timestamp
target: value
group_by: [series]
lags: [1, 7]
rolling_windows: [7]
cutoff: '2024-12-31T00:00:00Z'
missing_history: 'null'
```

Use the quoted string `'null'`, `drop`, or `error` for `missing_history`. The
operation appends `<target>__lag_<n>` then `<target>__rolling_mean_<n>` columns in
configured order. Lags count prior observations within each series; rolling means
shift by one observation before taking a complete window. This is not calendar
resampling: irregular frequency validation remains a task-specific training rule.

Inputs must already have strictly increasing unique aware timestamps per group,
nonnull group IDs, and finite complete numeric targets through the explicit
cutoff. Later rows are excluded; no hidden sort or imputation occurs. Duplicate
feature names/settings, zero windows and ambiguous/naive cutoffs reject. Windows
are bounded at one million observations. Derived lag types preserve int64/float64;
rolling means are float64. Missing-history policy is explicit. The source frame
and its declared signature remain unchanged. This step does not expand a model's
supported feature set: current univariate naive/ARIMA trainers still reject
configured exogenous features until that model contract is implemented.

## Fold-fitted preprocessing

The standalone preprocessing provider uses the optional `sklearn` profile:

```python
from gmldf.processing.preprocessing import FeatureSpec, fit_preprocessor

spec = FeatureSpec(
    features=["amount", "category"],
    numeric=["amount"],
    categorical=["category"],
    numeric_imputation="median",
    categorical_imputation="most_frequent",
    scaler="standard",
    unknown_categories="ignore",
    selector="variance",
)
fitted = fit_preprocessor(training_dataset, spec, run_context)
validation_matrix = fitted.transform(validation_dataset)
```

The caller explicitly grants `pandas_sklearn_preprocess`. Numeric and categorical
roles must be disjoint and cover the configured features exactly; extra target
columns are excluded. Imputation/scaling/selection default to `none`; unknown
categories default to `error`. The supported selector removes zero-variance
features learned in the training fold. All-missing training features reject.
There is no arbitrary class/import/callable dispatch.

Only the supplied training dataset enters fit. Transform validates names/types
and reuses the fitted policies; it does not fit, infer categories from validation,
or revise statistics. The input signature preserves selected feature order;
the output signature follows explicit numeric/categorical branches and the fitted
encoder/selector. Empty inference yields an empty matrix with that same width.
Refitting on all data requires another explicit fit and produces a distinct
instance without changing evaluated statistics.

Numeric model inputs become float64. One-hot categorical outputs remain sparse
when combined density permits it; the provider does not force a dense expansion.
The returned matrix is a native sklearn-compatible array/sparse matrix, not a new
processing engine or dataframe facade. Source frames remain unchanged. The fitted
component is serializable with its owning model pipeline; native loading belongs
to the approved model-bundle trust boundary. There is no standalone untrusted
pickle-loader API. Configuring classification/regression/clustering workflows
with this component remains the corresponding later AutoML task.

Implementation follows the official [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html),
[SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html),
[OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html),
[StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
and [VarianceThreshold](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html)
contracts. The exercised profile is scikit-learn1.9.1 on CPython3.11.18/macOS arm64;
its dependency constraints are in `requirements/sklearn.txt`.

## Native Polars row provider

Install `.[polars]` (Polars2.1.0/runtime32 2.1.0 in the exercised profile).
`PolarsEngine` implements select/rename/cast/filter/fill/sort using native Polars
expressions and the shared parameter/semantic cases. It imports no pandas, NumPy
or Arrow backend and performs no conversion through them. Missing Polars yields
an explicit dependency hint before handle access. Date/time formats and UTC
conversion remain explicit; lossy int casts, nonfinite values and output collisions
reject. The portable parameter models are shared independently of any backend.

Native CSV sources/results are also bound into the normal Python/CLI runtime:
`python -m gmldf run --config examples/data-polars/workflow.yaml --run-id polars_demo --output-dir runs`.
Only config chooses the engine; no pandas conversion or dependency probe occurs.
CSV supports explicit string/int64/float64/boolean/date/timestamp types, framing,
null/date settings and safe no-replacement/overwrite receipts. Decimal CSV and
Polars Parquet/model workflows remain unsupported until their verified provider
combinations land. Missing requested capabilities reject before business I/O;
other hosts/architectures remain unverified. Actual APIs follow the official
[Polars row operation docs](https://docs.pola.rs/api/python/stable/reference/dataframe/modify_select.html).

Polars relational operations use explicit null-unequal keys/coalesced join keys,
configured collision-free suffixes and unordered output comparison. Integer sums
use a wider native intermediate and strict int64 conversion so overflow rejects.
All-null sums remain null; count counts nonnull values. Decimal arithmetic and
unverified key types reject. Pandas and Polars both reject boolean-to-number casts.

## Native DuckDB row provider

`DuckDBEngine` supports the same six row operations on native
`DuckDBPyRelation` handles with `.[duckdb]` (DuckDB2.0.0, pytz2026.6).
Identifiers and scalar values are quoted separately; portable config never supplies
a SQL expression. Native materialization evaluates each requested step and freezes
its result without converting rows through pandas, NumPy, Arrow or Polars. A result
therefore does not rerun against a subsequently changed source table. The selected
profile is an eager in-memory batch contract; it does not promise unbounded
out-of-core processing or an enforced process-memory cap.

Sort adds a private ordinal to retain ties and removes it from the returned schema.
Casts reject fractional/infinite/overflowing integer values and boolean-number
coercion. Integer text must contain signed decimal digits. Explicit formats govern
time parsing; aware dates require explicit UTC mode. Timestamp comparisons use UTC
instants. DuckDB renders aware values in the existing connection's timezone; the
provider does not change that caller setting or close its connection. Nanosecond
physical timestamp profiles are unverified. The timezone conversion dependency is
pinned because actual aware result fetching requires it.

The normal Python/CLI runtime now binds native CSV sources/results and all eight
row/relational operations. Run `examples/data-duckdb/workflow.yaml` with the same
`gmldf run` entry point. Parquet/ML and other unverified DuckDB combinations still
reject explicitly. See the official [DuckDB relational API](https://duckdb.org/docs/current/clients/python/relational_api).

DuckDB joins use qualified quoted keys, SQL null-unequal equality, coalesced keys,
explicit collision-free suffixes and materialized results. Aggregation retains
null groups/all-null sums and rejects int64 overflow instead of narrowing the
wide native sum. Decimal arithmetic remains an explicit unsupported pair.


For DuckDB invocation, omit a session to create one owned in-memory connection
with native external SQL access disabled. It opens only after pure preflight and
closes on success/failure/cancellation. CSV file access uses the explicit provider
paths, not unrestricted SQL. Supplied DuckDB connections are borrowed through an
owned duplicate cursor sharing the database. The parent connection, pending query
results and settings stay untouched; session-local settings/temp objects are not
inherited by a duplicate cursor. The actual execution timezone is recorded in
runtime identity. Aware CSV timestamps serialize as UTC instants. No driver
connection or native result rows are serialized into run metadata.

Native Spark row processing uses `gmldf.processing.spark.SparkEngine` with a
caller-supplied batch Spark DataFrame in a `DatasetRef`. Install `gmldf[spark]`
with `requirements/spark.txt`; the tested profile is Python 3.11.18, PySpark
4.3.0 / Py4J 0.10.9.9 and Temurin JDK 21.0.13.1+2 on macOS arm64. Java is a
host prerequisite, not installed by the library. Set `PYSPARK_PYTHON` to the
same supported interpreter before starting your session. No pandas API on Spark,
Spark Connect, automatic session creation or Spark CSV workflow binding is claimed
by this processing-provider slice.

Spark retains distributed native frames. Row counts are unknown unless computed
by a consumer. Temporal casts require an existing UTC SQL session, explicit
strftime formats (verified tokens `%Y %m %d %H %M %S %z`) and `utc: true` for
an offset conversion. Unsupported formats/timezones reject; the library never
changes the caller's ANSI, timezone, session, cache or Spark lifecycle. Invalid
casts reject under either ANSI setting rather than silently creating nulls.
Distributed row order is unspecified until explicitly sorted. Tied sort keys do
not define a total order; supply a deterministic tie-breaking key when required.

Spark native relational operations include named two-input inner/left/right/full
joins and grouped sum/count/mean/min/max. They never collect business rows to the
driver or convert through pandas. Null keys do not match, duplicate keys multiply,
wide intermediate integer sums reject overflow even with ANSI disabled, and null
groups/all-null aggregates retain the portable semantics. Group/join result order
is unspecified. Callers retain ownership of the lazy native batch frame and its
source resources until downstream consumers complete.

For Spark-only verification, the complete row/relational suite also runs from a
standard-pip installed wheel with no pandas, NumPy, PyArrow, Polars or DuckDB.
Both the caller's source frames and the caller's SQL settings remain usable after
processing. External Databricks/Snowflake hosts require their own compatibility
evidence; a local JVM pass does not establish platform compatibility.
