# Generic classification

Install `gmldf[sklearn]` in a supported Python 3.11+ environment. The pinned,
independently tested dependencies are in `requirements/sklearn.txt`. From this
checkout, `python -m pip install -e '.[sklearn]'` installs the same profile.

The small synthetic recipe supplies its own features, metric and candidate list:

```sh
python -m gmldf run --config examples/classification/workflow.yaml \
  --run-id classification-demo --output-dir runs
```

The config explicitly selects classification, an accuracy metric, a prior dummy
classifier and logistic regression with two C choices. Only these three resolved
trials run; installing another estimator never adds it. The dummy is eligible
because it is listed. `ml.preprocessing` gives numeric/categorical feature roles,
scaling and the unseen-category policy. Learned transforms fit within each trial's
training partition. The stratified split declares validation/test fractions and a
seed; every partition must contain every class. Group-aware and temporal CV use explicit protocols described in
[evaluation](evaluation.md).

Validation chooses the winner. Its configuration and a newly fitted feature
pipeline train on train+validation, then assess the untouched test partition once.
The default model is this evaluated artifact. `ml.refit_on_all_data: true` creates
a distinct full-data model, keeping the evaluated artifact, validation/test report
and fit counts. The shared trial/time budget and process cancellation also cover
assessment/refit. Nonconvergence fails a trial; it is never silently accepted.

Use the returned `training.model.uri` in `examples/classification/inference.yaml`.
Set an approved artifact root and explicitly permit pickle for trusted models:

```sh
python -m gmldf run --config examples/classification/inference.yaml \
  --run-id classification-inference --output-dir runs \
  --trusted-artifact-root /absolute/path/to/training/run \
  --allow-pickle
```

Use the CLI's `--help` for the current trust arguments. Loading/prediction never
fit preprocessing or estimators. The supplied inference rows include an unseen
category; the recipe deliberately configures `unknown_categories: ignore`.
Inference sources contain exactly the stored feature names/types/order.

Predictions include a label and `probability_0`, `probability_1`, etc.; the saved
`training.pipeline.class_labels` list gives their class order. A loaded classifier
also exposes `.classes`. Accuracy/log-loss support multiple classes; binary F1,
precision, recall and ROC AUC require explicit `split.positive_label`. Probabilities
must be finite and normalized. No universal model-quality threshold is implied by
this synthetic acceptance example.

An explicitly enabled bounded Polars → pandas transfer also supports these same
listed classifiers. Add the `transfer` extra and `ml.input_transfer` route/limits;
processing stays in Polars and only ML input materializes in pandas. Unsupported
or unsafe routes reject without switching engines.
