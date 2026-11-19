# Native Spark ML candidates

T055 is in progress. The leaf adapters fit native PySpark4.3.0 pipelines for
`pyspark.logistic_regression` (explicit multinomial classification) and
`pyspark.linear_regression` (normal solver/squared-error regression). The
`spark_ml` extra adds only NumPy2.4.6 to the tested Spark/Py4J profile; pandas,
Arrow and sklearn are not required. Native ML needs the caller's classic Spark
session and compatible Java runtime; Connect/remote-platform evidence is pending.

Explicit numeric/categorical roles reuse the feature configuration contract.
Mean/median numeric imputation, numeric standard scaling, categorical indexing
and one-hot encoding fit only the supplied training frame. Unknown categories
can error or encode as zeros. Numeric scaling uses native Spark sample standard
deviation; pipelines are not claimed to match sklearn's fitted coefficients.
Categorical imputation and variance selection reject until supported. Targets
are finite numeric values for regression, or nonnull string/integer classes for
classification. Exact integer-to-double conversion is checked when needed.

Predictions remain native distributed Spark frames. The adapters do not collect
business data or convert it to pandas. Native model parameters/class metadata
are available on the driver, as required by Spark's fitted model API. The caller
session stays usable, and native PipelineModel persistence/reload preserves
predictions without fitting.

The current leaf fit rejects deadline/cancellation callbacks before accessing a
frame. It does not claim enforceable Spark budgets. Versioned configurable domains are registered (regParam0.01/0.1/1.0, elasticNetParam0, maxIter100, tol1e-6). Executing configured search, split
protocols, supported cancellation/resource semantics, and core immutable artifact
integration remain the next T055 slices; this is not a completed public workflow.

Verified initial host: CPython3.11.18/macOS arm64, PySpark4.3.0,
Py4J0.10.9.9, NumPy2.4.6, Temurin21.0.13.1+2. Run explicit native checks:

```sh
JAVA_HOME=/absolute/path/to/jdk/Contents/Home SPARK_LOCAL_IP=127.0.0.1 \
  .venv/bin/python -m pytest tests/integration/automl/test_spark_ml.py -m integration -q
```

Source APIs: [Spark native pipelines](https://spark.apache.org/docs/4.3.0/ml-pipeline.html)
and [classification/regression](https://spark.apache.org/docs/4.3.0/ml-classification-regression.html).

Evidence for this adapter slice:3 real local JVM checks plus9 parameter/lazy-import
checks and package isolation (13 checks in a clean standard-pip Spark-ML-only
environment). The later default-domain checks also pass in that profile. All396
current unit tests pass. T055 remains incomplete until its remaining workflow,
artifact, split/evaluation and supported resource semantics meet acceptance.

The native worker helper now scopes owned work to a unique local job group,
monitors the shared deadline/cancellation predicate, cancels that group only,
and restores all caller job properties. Callbacks must be nonblocking and safe
to call from its monitor thread. Real checks prove a concurrent caller job keeps
running. Classic Spark4.3.0 local masters are supported for this helper;
local-cluster/remote/Connect modes remain unverified and reject before work.
The leaf fit still rejects callbacks unless composed inside a supported runner;
full training-runner integration remains pending.

Native holdouts now require `split.row_id_column`, a unique nonnull string/int64
identity excluded from learned features and target. They rank stable identities
using the declared seed, select exact per-class holdout sizes for classification
(or whole-population sizes for regression), and reject empty strata/cohorts.
Membership is invariant to repartitioning; feature rows remain native Spark
frames. Ranking sorts identity/label columns, then joins identities back to the
original frame. Regression uses one global rank window and may need an optimized
partitioned implementation for very large identity sets; it never collects
feature rows onto the Python driver.

Native evaluation supports accuracy/log loss for the classifier and
MAE/MSE/RMSE/R² for regression, with the core metric direction contract. Labels
map through the fitted class order; unknown labels, invalid targets,
nonconstant-population requirements for R², and non-finite scores reject.
Inference checks native predictions/probabilities before returning a distributed
result, including overflow from otherwise finite numeric inputs. Other native
metric/profile pairs remain unsupported. Spark-aware domain resolution validates
its explicit identity-bearing holdout config without importing SDK packages.
