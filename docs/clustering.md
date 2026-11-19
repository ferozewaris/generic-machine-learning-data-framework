# Generic clustering

Install `gmldf[sklearn]` with `requirements/sklearn.txt`. The synthetic recipe
explicitly lists KMeans, two cluster-count choices, a silhouette metric, learned
feature preprocessing and a bounded held-out assessment:

```sh
python -m gmldf run --config examples/clustering/workflow.yaml \
  --run-id clustering-demo --output-dir runs
```

`split.row_id_column` must be unique, nonnull int64/string data. It is a required
prediction input and survives assignments in original row order; it never trains
preprocessing or cluster centers. `ml.features` and preprocessing roles are
explicit. Unknown/installed-but-unlisted clustering estimators never run.

The training/assessment split declares its fraction/seed and positive bounded
`max_assessment_rows`. Each candidate fits preprocessing and KMeans on training
rows, then assigns assessment rows. Silhouette/Calinski-Harabasz maximize and
Davies-Bouldin minimizes. `holdout_external` instead requires explicit discrete
`ml.target` labels and adjusted Rand; those labels never train the model.
Degenerate assignments and nonfinite metrics fail. Sparse silhouette/adjusted
Rand are supported; sparse Calinski-Harabasz/Davies-Bouldin and the corresponding
categorical preprocessing combinations reject without dense conversion.

This metric describes the explicitly named selection cohort's geometry or label
agreement. It is not classification accuracy or an unbiased final test estimate.
Results record `assessment.protocol`, assessment `row_count` and `split_id`;
`validation_score` is the shared selection-score field and `test_score` stays null.
The default model is the selected evaluated pipeline fitted on training rows;
there is no hidden train+holdout refit or extra assessment fit.

The `ml.assignments` output alias writes the evaluated model's assignments for
all supplied input rows. The shared Python result stores this dataset in
`training.predictions`. `ml.refit_on_all_data: true` separately refits selected
parameters/preprocessing on all supplied rows and returns that new artifact while
preserving the original evaluated artifact/report/assignments. Cluster integer
labels need not align across different artifacts.

Set the returned `training.model.uri` in `examples/clustering/inference.yaml`.
Only trusted model roots with separate executable-pickle permission can load:

```sh
python -m gmldf run --config examples/clustering/inference.yaml \
  --run-id clustering-inference --output-dir runs \
  --trusted-artifact-root /absolute/path/to/training/run \
  --allow-pickle
```

Inference requires exactly the stored row-ID/features names, types and order.
No fit occurs. Output has the declared row-ID column and integer `cluster`.
New row IDs are allowed; missing/duplicate IDs reject. Reloading the same artifact
preserves its assignments.

The same KMeans path works after explicitly enabled bounded local Polars → pandas
ML input transfer (`transfer` extra). Processing and ordinary outputs remain in
Polars; assignment outputs use the training engine writer. Unsupported/distributed
routes reject before collection. The example quality threshold is synthetic
acceptance evidence, not a universal promise about clustering quality.

Default output publication refuses existing destinations. Copy the example or
configure fresh output paths for another run.
