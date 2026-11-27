# Group-aware and temporal cross-validation

Explicit pandas classification/regression CV is available with the `sklearn`
extra (or `xgboost` for configured CPU XGBoost candidates). Existing holdout
protocols retain their behavior. Spark, forecasting, clustering, and combined
group/time CV are unsupported combinations and reject explicitly.

The `group_kfold` partitioner uses declared `ml.group_columns`, a seeded whole-
group test holdout and shuffled group folds within development data. Its config
requires `n_splits` (2..20), `test_fraction` and `seed`. The fraction applies to
unique composite groups, not rows. Group fields must be nonnull string/int64
columns excluded from learned features and target. A group never crosses
train/validation/test boundaries within a fold. Each development row appears in
one validation fold; test groups never enter development folds.

The `temporal_cv` partitioner requires `ml.time_column`, `n_splits` (2..20),
`validation_steps`, `gap_steps`, and explicit UTC `test_start`/`test_end`. Steps
mean distinct observed timestamps, not rows or elapsed durations. Equal-timestamp
rows stay together. Development timestamps precede test_start; the last gap_steps
are excluded before test. Each expanding training fold similarly excludes its
gap_steps before the next validation window. Test boundaries are inclusive;
source rows after test_end reject rather than being silently consumed. Timestamps
must be aware and have microsecond precision. Combined group/time protocols are
not yet supported.

Classification requires homogeneous string/integer labels and complete class
support in every cohort. Binary metrics require an explicit positive_label.
Regression targets must be finite and exactly representable. Empty folds,
insufficient groups/history, invalid labels, or invalid timestamp populations
reject before fitting. Fold data is sliced lazily from development-only storage,
so the partitioner does not duplicate wide feature tables for every fold.

Partition acceptance checks: `tests/contract/automl/test_group_time_cv.py`.
Underlying primary APIs: [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html),
[GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
and [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

Each configured candidate trial fits a fresh preprocessing/model pipeline per fold.
Selection uses the unweighted arithmetic mean of finite validation fold scores,
with the configured metric direction. `CandidateRecord.fold_scores` records each
fold's identity, score and train/validation row counts; temporal folds also record
UTC training cutoff and validation bounds. `fit_count` counts candidate fold fits,
not candidate trials. Assessment and optional full-data refit have separate counts.
A controlled failed fold retains completed fold scores and known fit attempts.
If a worker is forcibly stopped, in-flight fold counts are unknown rather than
invented; earlier completed trial evidence is preserved.

After selection, a fresh pipeline fits all development rows and assesses test
once. For temporal CV, this excludes the declared pre-test gap. Optional
`refit_on_all_data` uses the selected parameters and all source rows, including
gap/test rows, in a distinct artifact; the original report is preserved. Temporal
artifacts store their actual UTC fit cutoff, checked on trusted reload. Inference
requires only learned features; group/time identity fields are never learned.

Example split blocks (replace the existing `ml.split`):

```yaml
# With ml.group_columns: [entity_id]
method: group_kfold
n_splits: 3
test_fraction: 0.2
seed: 42
```

```yaml
# With ml.time_column: observed_at
method: temporal_cv
n_splits: 3
validation_steps: 5
gap_steps: 2
test_start: '2024-02-20T00:00:00Z'
test_end: '2024-02-29T00:00:00Z'
```

For binary metrics, add `positive_label` to the split block. Regression R² needs
nonconstant cohorts of at least two rows; MAPE rejects zero target values,
including in the untouched test cohort, before any candidate fit.

Public Python/CLI acceptance: `tests/e2e/test_cv_recipe.py`.
