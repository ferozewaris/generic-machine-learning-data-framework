# Spec: Configured AutoML, Tuning, and Evaluation

Module id: `automl`
Status: Revised to confirmed intent — implementation details remain draft
Depends on: core-contracts, processing

## Objective

For the user's explicit ML task, algorithm list, and metric, return the best successfully evaluated listed candidate within configured tuning limits. Supply sensible versioned parameter ranges without expanding the user's candidate list.

The [confirmed intent](docs/intent/generic-data-ml-library.md) requires classification, regression, forecasting, and clustering in the first release. None is a follow-up release.

Implemented local paths include explicit naive/ARIMA forecasting and scikit-learn
classification/regression/clustering, with versioned domains, bounded owned workers, fold-local
preprocessing, validation-only selection, untouched assessment, immutable bundles,
trusted no-fit inference and separate optional full-data refit. See
[forecasting](docs/forecasting.md), [classification](docs/classification.md),
[regression](docs/regression.md) and the task backlog for profile-specific evidence.
Further integrations and external tracking remain
in progress or pending; examples are equal-status acceptance fixtures, not
smaller first-release scopes.

## Tech Stack

Optional scikit-learn, XGBoost, PySpark ML, statsmodels ARIMA, and Prophet integrations.
Each requested family needs a concrete compatible first-release implementation, not a stub.
Prefer existing backend tuning facilities or a small bounded search over a custom optimizer framework.
Dependency versions, exact candidate variants, and default ranges require documented compatibility decisions.

## Provider Contract

```python
def train(
    dataset: DatasetRef, spec: MLSpec, context: RunContext
) -> TrainingResult: ...
```
Algorithm ids distinguish backend variants. Implementations declare task/engine/host compatibility, parameters, fit/predict behavior, persistence, and enforceable limits.
AutoML consumes processing contracts and returns core result types; it does not import lifecycle orchestration.

## Configuration and Search Requirements

- Require explicit task (`classification|regression|forecasting|clustering`), a nonempty unique list of algorithm ids, and a task-valid selection metric.
- Never infer task, discover all installed algorithms for search, switch processing engines, substitute algorithm variants, or add an unlisted baseline.
- For every listed algorithm, resolve omitted search ranges from its versioned library defaults. Validate overrides and merge only supported keys; explicit fixed parameters stay fixed. Record the final search specification and defaults version.
- Invalid task/algorithm/metric/domain combinations fail before data access/fitting where detectable. Unknown/missing installed providers produce actionable capability errors.
- Require positive finite trial/time limits. Search only resolved supported domains. Count each initiated candidate configuration once; report fold fits, final assessment refits, and optional full-data refits separately.
- Task config additionally defines features/target where applicable, split/assessment protocol, seeds, and time/group/horizon/frequency semantics when required.
- Processing stays with the configured engine. A candidate requiring a different engine is allowed only through an explicitly enabled supported transfer with enforced row/byte limits. Reject unsafe or unbounded collection.
- Learned imputation/encoding/scaling/selection fits inside each training fold. No test data or validation-fitted preprocessing may influence candidate selection.

## Task-Specific Evaluation

- Classification: validated labels and metric-compatible predictions/probabilities; stratified, group-aware, or temporal holdout/CV as explicitly configured.
- Regression: numeric target validation, metric-compatible holdout/CV, group/time separation where selected.
- Forecasting: causal features and origin-based forecasts; temporal holdout/backtesting with declared horizon/frequency. Predictions cannot observe held-out targets. Small one-series examples do not limit the generic library to that business use case.
- Clustering: explicitly declared assessment protocol and valid internal metric or external labels, degenerate-cluster checks, and documented inference support. Do not force supervised accuracy semantics onto clustering.
- Rank finite validation/CV/assessment scores using the declared metric direction; validate any user direction override against the metric definition. Ties follow configured candidate order.
- Baselines appear only when listed; examples may list one deliberately, and it may win.
- After supervised/time-series selection, refit the selected pipeline on train+validation, assess once on untouched test data, and preserve that evaluated pipeline. The test set cannot alter selection or parameters.
- Clustering follows its declared assessment contract; results identify which data the reported metric describes.
- Split-aware preprocessing and untouched evaluation follow the separation described in [scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

## Optional Full-Data Refit and Results

- `ml.refit_on_all_data` defaults to false. Default returned `model` is `evaluated_model`, with its exact fit data/cutoff and assessment evidence.
- If true, preserve the evaluated artifact/report, fit the selected configuration on all eligible data supplied to this training run, and return a separately identified `refit_model` as `model`.
- Do not search again, fetch unrequested future data, reuse test scores as refit-model scores, or mutate the evaluated artifact. Record refit dataset identity, cutoff, parameters, preprocessing, and operation duration.
- Forecast origin comes from the chosen artifact's actual fitted cutoff. Ordinary inference never refits.
- Refit is part of the declared overall deadline and output contract. If requested refit fails, report failure and preserve any completed evaluated artifacts; do not silently return success with a different model.
- Trial records include id, resolved parameters/default version, fold scores, seed, duration, status, and safe failure reason.
- Candidate-specific fit failure can fail a trial; auth/policy/shared-data errors and cancellation terminate the stage. No completed candidates means no winner.
- Stop starting fits at expiry and terminate supported library-owned workers. Unsupported limit-enforcement modes fail preflight.
- Results include selected model identity, feature signature, trial evidence, metric/direction, validation and test/assessment evidence, fitted cutoffs, resolved search domains, data/environment identity, and reproducibility limits.

## Commands

Proposed after implementation:
```sh
python3 -m pytest tests/unit/automl tests/contract/automl -q
python3 -m pytest tests/integration/automl -m integration -q
python3 -m gmldf run --config examples/classification/workflow.yaml --profile local --run-id classification-demo --output-dir runs/classification-demo
```

## Project Structure

`src/gmldf/automl/`: task protocols, candidate registry, default spaces, bounded search, selection and refit.
`tests/unit/automl/`: domain/ranking/budget/error checks.
`tests/contract/automl/`: task/candidate/refit contracts.
`tests/integration/automl/`: actual backend fits and persistence compatibility.

## Code Style

Use typed contracts; name metrics `validation_score`, `test_score`, or `assessment_score`, with direction and model identity.
Never label a prior evaluated score as a score measured on the optional full-data-refitted artifact.

## Testing Strategy and Success Criteria

1. Only listed algorithms are fitted, including an explicit test that installed/unlisted algorithms and baselines never run.
2. Defaults and valid overrides produce recorded versioned search spaces; invalid overrides and missing task/metric/candidates fail before fitting.
3. Validation-only oracle ranking, tie rules, failed/NaN trials, and all-candidates-failed behavior are deterministic. Test-target mutation cannot change selection.
4. Fold-local preprocessing and causal/group/time tests prove isolation; forecasts return the declared horizon from the correct origin.
5. Trial/time limits and in-process cancellation are enforced with controlled workers/clocks, including refits; unsupported enforcement is rejected.
6. All four task families and every requested model integration have real contract/integration evidence for declared combinations.
7. Default results preserve the evaluated pipeline; optional full-data refit returns a separate artifact, preserves the original report, updates fit cutoff, and never relabels scores or mutates selection.
8. Explicit bounded cross-engine transfer succeeds only for a declared supported route; disabled, oversized, unknown-size, and unsupported routes reject before collection.
9. An explicitly listed baseline can win; no universal accuracy improvement or global optimum is promised.

## Boundaries

- Always: honor the user-selected task/candidates/metric/engine, validate domains, retain complete evaluated evidence, enforce limits.
- Ask first: change the confirmed candidate-selection or refit semantics.
- Never: add unlisted algorithms, leak evaluation data, collect without bounds, or claim full-data-refit scores were measured.

## Remaining Technical Choices

- Exact supported candidate variants per task/backend and concrete versioned default search ranges.
- Provider-specific forecast/group/CV and clustering assessment limitations, documented in the support matrix.
- Hardware/dependency profiles and trust-approved persistence formats. Business thresholds are dataset-specific user config, not one fixed release criterion.


## Classification protocol compatibility choices (T046 implementation)

The local protocol starts with explicitly listed `sklearn.dummy_classifier`
(prior baseline) and `sklearn.logistic_regression`; no candidate is added unless
listed. Candidate fitting/search/lifecycle composition is tracked in T047/T048.
`split.method: stratified_holdout` requires positive `validation_fraction`,
`test_fraction` with sum below one and an explicit 32-bit `seed`. Split membership
is positional, disjoint and hashed with the declared source version/config.
Every train/validation/test partition must contain every label; insufficient
class support rejects. Integer/string labels must be homogeneous and nonnull.

Accuracy and log loss support multiple classes. F1/precision/recall/ROC AUC
currently require binary labels and explicit `split.positive_label`; undefined
precision/recall divisions score zero. Probability arrays must match sorted
stored classes, contain finite values in [0,1] and normalized rows. This follows
[the sklearn probability metric contracts](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html).
[Stratified splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
never fits feature transformers. Fold preprocessing takes explicit `FeatureSpec`
roles, fits only training rows, and only transforms validation; test preprocessing
is deferred until selected-model assessment. Temporal/group/CV variants and their fit accounting are documented in
[evaluation](docs/evaluation.md) (T056).


Classification config carries fitted-transform intent in `ml.preprocessing`:
`numeric` and `categorical` lists must form the explicit disjoint complete roles
for `ml.features`. Imputation/scaling/unknown-category/selection policies use
`FeatureSpec` fields. Preprocessing cannot override `ml.features` or add arbitrary
classes/callables. Current native naive/ARIMA forecasting rejects nonempty
`ml.preprocessing`; accepting the shared config field never silently applies or
ignores unsupported learned transforms.

Classification's bounded training provider uses the existing library-owned worker
and shared monotonic budget for every trial, selected-model assessment and
optional full-data refit. Selection workers receive only training/validation
partitions; changing the already separated test labels cannot change their
ranking. Convergence failure is a failed candidate, while invalid shared data,
policy, cancellation or deadline failures terminate the stage with known trial
evidence. A listed prior baseline may win; an unlisted baseline never runs.
Assessment refits preprocessing and the selected estimator on train+validation,
then measures test performance once. Optional full-data refit creates a distinct
pipeline/artifact while retaining the evaluated model's original report. Fitted
classification payloads use `gmldf.sklearn.classifier.pickle.v1`; public trusted
loading and workflow composition are tracked in T048.

## Regression protocol compatibility choices (T049 implementation)

The local regression protocol validates explicitly listed
`sklearn.dummy_regressor` (mean baseline) and `sklearn.ridge`; concrete candidates
and workflow/lifecycle integration are T050. `random_holdout` requires explicit
validation/test fractions and seed. It splits positional indices without using
target values, then keeps independent copies of each partition.

Targets must be finite numeric values; boolean/string targets and integer values
that lose precision when represented as real numbers reject. MAE, MSE, RMSE, R2
and MAPE have their declared core metric direction. MAPE rejects zero actual
values; R2 rejects fewer than two or constant actual values instead of replacing
undefined results with finite defaults. Other nonfinite scores/predictions reject.
These choices follow the
[sklearn regression metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
and explicitly avoid the default finite replacement described for
[R2](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html).

Regression's concrete sklearn variants are `DummyRegressor(strategy="mean")`
with no tunable parameters and `Ridge(solver="lsqr")` with positive `alpha`,
positive `tol` and `max_iter` in 1..10000. Versioned defaults search
`alpha: [0.1, 1.0, 10.0]`, `tol: [0.0001]`, `max_iter: [1000]`.
The solver is fixed for the verified sparse/dense preprocessing profile.
Raw feature signatures and fitted preprocessing are stored with each estimator;
owned serialization roundtrips predict without refitting.

## Clustering protocol compatibility choices (T051)

The first concrete candidate is explicitly listed `sklearn.kmeans` with supported
predict semantics; fitting/budgets/lifecycle/recipe integration is T052. Clustering
uses an explicitly configured `holdout_internal` or `holdout_external` protocol,
validation fraction/seed, a unique nonnull string/int64 `row_id_column` and
`max_assessment_rows >= 3`. Train/assessment cohorts are disjoint positional
partitions. Identity and external labels cannot be learned features. Assessment
size rejects before model fitting; no silent sampling or distributed collection.

Internal metrics are Euclidean silhouette, Calinski-Harabasz or Davies-Bouldin.
External adjusted Rand requires a declared nonnull discrete `ml.target` label
column and `holdout_external`; labels never train the estimator/preprocessor.
Every assessed batch needs 2..(rows-1) nonnegative integer clusters, finite features
and a finite metric. Sparse silhouette/adjusted Rand are supported; sparse
Calinski-Harabasz/Davies-Bouldin reject without dense conversion.

These metrics describe the named held-out assessment cohort's geometry or label
agreement; they are not supervised accuracy or a separate untouched test score.
Selection reuses that cohort, so its metric is selection evidence, not an unbiased
final test estimate. An optional later full-data refit must retain that report and
the original evaluated pipeline separately. Definitions follow
[sklearn clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

KMeans uses the pinned sklearn native `lloyd` variant with configured tuning seed,
`n_clusters` in 2..1024, `n_init` in 1..128, `max_iter` in 1..10000 and positive
tolerance. Versioned defaults search cluster counts [2,3,4,5] with n_init10,
max_iter300 and tol0.0001. Invalid parameters/seeds reject before fitting;
collapsed fits fail explicitly. Row identity is validated before fitting or
prediction and is never a learned feature. Assignments retain original input row
order/IDs. Labels are local to a fitted artifact and need not align across a
separate full-data-refitted artifact.

Clustering assessment results record `protocol`, assessment `row_count` and the
membership `split_id` together. These optional core assessment fields are omitted
for existing reports and reject incomplete population metadata. The shared
`validation_score` field holds clustering's explicitly named selection-cohort
metric; `test_score` remains null because this protocol has no separate final
test population. Training assignments refer to the evaluated artifact. A separate
full-data refit keeps that report/assignment evidence; run inference against its
own immutable artifact for its new cluster labels.

## Optional native profiles (T053/T054)

`xgboost.classifier` / `xgboost.regressor` use native CPU histogram Boosters and
fold-fitted sklearn preprocessing, retaining original discrete class labels.
Only configured algorithms run; v1 domains and fixed overrides feed the shared
supervised holdout runner. See [XGBoost](docs/xgboost.md) for exact supported
parameters, native runtime needs and trusted pickle loading.

`prophet` uses the shared univariate temporal forecasting contract, explicit
linear/flat growth and Fourier seasonality orders, and the versioned configured
domain. Fitting is scoped to owned workers; native Stan subprocesses share their
process group for cancellation. Artifacts use native JSON with microsecond time
precision and trusted no-fit loading. See [Prophet](docs/prophet.md) for exact
parameter/runtime constraints and tested profile evidence. Unsupported custom,
exogenous, grouped, GPU and distributed variants do not silently fall back.

## Native Spark ML provider (T055)

The `SparkTrainer` and Spark lifecycle providers implement native classifier and
regressor search, exact stable-id holdouts, configured metric direction,
training-only preprocessing, evaluated/separate-refit artifacts and no-fit native
prediction. Resource control scopes local job groups and preserves caller work.
See [Spark ML](docs/spark-ml.md) for precise config, supported metrics, serialization
bounds and execution limitations. This provider-contract capability does not
claim remote Spark/Connect or public Spark CSV runtime binding.
