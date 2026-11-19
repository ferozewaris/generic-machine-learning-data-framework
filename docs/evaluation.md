# Group-aware and temporal cross-validation

T056 is in progress. Partitioning is implemented and tested; tuning, fold-score
accounting and artifact integration remain pending. Existing holdout training
paths remain unchanged until that integration is complete.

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
