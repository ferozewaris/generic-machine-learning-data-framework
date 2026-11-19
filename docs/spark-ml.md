# Native Spark ML profile

The `spark_ml` extra pins PySpark4.3.0/Py4J0.10.9.9/NumPy2.4.6. It does not
require pandas, Arrow, sklearn or SciPy. Current native evidence uses
CPython3.11.18/macOS arm64 with Temurin21.0.13.1+2. Other platform/runtime
combinations need separate evidence.

`SparkTrainer` and `gmldf.model_lifecycle.spark` implement the existing provider
contracts using a caller-supplied classic Spark session. This native ML provider
is available directly; public Spark CSV/runtime binding remains separate work.
The library does not create, stop or reconfigure the host session.

Supported algorithms are explicitly listed `pyspark.logistic_regression`
(multinomial classification) and `pyspark.linear_regression` (normal solver,
squared-error loss). The v1 domain is regParam0.01/0.1/1.0, elasticNetParam0,
maxIter100 and tol1e-6. Fixed `parameters` and finite `search_space` lists override
these values. Only configured algorithms/trials run. Classification supports
accuracy/log_loss; regression supports mae/mse/rmse/r2. R² requires multiple,
nonconstant assessment targets. Core metric directions determine selection.

Use `stratified_holdout` for classification or `random_holdout` for regression,
with explicit validation/test fractions, seed, and `split.row_id_column`. The
identity must be a unique nonnull string/int64 column excluded from target and
learned features. Stable seeded ranks select exact per-class cohort sizes (or
whole-population sizes for regression). Empty strata/cohorts reject. Membership
is invariant to repartitioning, and feature rows remain distributed. Regression
uses a global identity rank window, which may need a partitioned implementation
for very large identity sets; it never collects feature rows to Python.

Numeric/categorical feature roles use the existing preprocessing config. Native
mean/median imputation, numeric scaling, categorical indexing and one-hot
encoding fit only each training population. Unknown categories error or encode
as zeros. Spark scaling uses sample standard deviation; fitted coefficients are
not claimed to match sklearn. Categorical imputation and variance selection
remain unsupported. Classification preserves string/int64 labels in Spark's
alphabetical order after string conversion, reflected in `class_labels` and
numbered probability columns.

One training budget covers splits, trials, assessment, serialization and optional
full-data refit. A unique local job group scopes each native phase. The monitor
checks deadline/cancellation, cancels that group only, and restores caller job
properties. Cancellation callbacks must be nonblocking and thread safe. Native
checks prove a concurrent caller job remains usable. Classic Spark4.3.0 local
masters are supported; local-cluster/remote/Connect cancellation modes reject
before work. Fits and predictions stay native; only learned parameters, labels
and scalar metadata reach the driver. Predictions/probabilities and scores must
be finite, including when finite inputs overflow model arithmetic.

Validation selects parameters; the selected pipeline is refitted on
train+validation and assessed once on untouched test rows. The default returned
artifact represents that evaluated pipeline. Optional full-data refit produces a
separate artifact without changing its original report. Known completed trials
and artifacts survive failures/cancellation through the shared core contracts.

The `gmldf.pyspark.pipeline.zip.v1` payload stores native PipelineModel files and
typed fitted metadata. Bounded uncompressed archives reject unsafe paths,
symlinks, duplicate/ambiguous metadata, unsupported versions and unapproved stage
classes before Java loading. Loading validates selected parameters, fitted row
count, feature/preprocessing/class identity, native stage layout and finite model
parameters. Immutable local bundles require the explicit
`local_spark_model_bundle_save` capability. Trusted load additionally requires
approved roots and native deserialize/predict capabilities. No pickle or fit runs
at inference. Direct native loading/inference with cancellation/deadline context
is not yet supported and rejects explicitly.

Run the real JVM acceptance checks explicitly:

```sh
JAVA_HOME=/absolute/path/to/jdk/Contents/Home SPARK_LOCAL_IP=127.0.0.1 \
  .venv/bin/python -m pytest tests/integration/automl/test_spark_ml.py \
  tests/integration/automl/test_spark_budget.py \
  tests/integration/automl/test_spark_splits.py \
  tests/integration/automl/test_spark_training.py -m integration -q
```

Independent constraints: `requirements/spark_ml.txt`. Unit archive/preflight
checks are in `tests/unit/test_spark_archive.py` and
`tests/unit/test_spark_ml_config.py`. Final task counts/evidence are maintained in
the backlog.

Source APIs: [native pipelines](https://spark.apache.org/docs/latest/ml-pipeline.html),
[classification/regression](https://spark.apache.org/docs/latest/ml-classification-regression.html),
[job groups](https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.SparkContext.setJobGroup.html)
and [scoped cancellation](https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.SparkContext.cancelJobGroup.html).
