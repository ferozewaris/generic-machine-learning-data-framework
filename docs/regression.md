# Generic regression

Install `gmldf[sklearn]` using the pinned profile in `requirements/sklearn.txt`.
The small synthetic example explicitly configures random holdout fractions/seed,
raw features, fold-fitted preprocessing, RMSE, a mean baseline and two Ridge
regularization choices:

```sh
python -m gmldf run --config examples/regression/workflow.yaml \
  --run-id regression-demo --output-dir runs
```

Only listed candidates run. `sklearn.dummy_regressor` is the mean baseline;
`sklearn.ridge` uses the verified `lsqr` solver with finite positive alpha/tolerance
and a bounded iteration limit. Default domains are versioned and overridable.
Input targets must be finite numeric values, with no silent integer precision
loss. Boolean/string labels and unbounded/unsupported engine transfers reject.

The declared random holdout uses positional membership independent of target
values. Each trial fits learned transforms only on training rows and ranks on
validation. The selected configuration refits its preprocessing and estimator on
train+validation, assesses test data once, and returns this evaluated artifact.
`ml.refit_on_all_data: true` returns a distinct full-data artifact while preserving
the evaluated artifact and report. Trial/time bounds, known failure evidence and
cancellation reuse the shared supervised worker contracts.

MAE/MSE/RMSE/MAPE minimize; R2 maximizes. MAPE rejects zero actual targets. R2
rejects constant actual values or fewer than two observations. Undefined or
nonfinite scores never receive fabricated finite replacements. The example's
numerical tolerance is synthetic acceptance evidence, not a universal promise
about model quality.

Set `model.uri` in `examples/regression/inference.yaml` to the returned
`training.model.uri`. Load only trusted bundles with explicit permission:

```sh
python -m gmldf run --config examples/regression/inference.yaml \
  --run-id regression-inference --output-dir runs \
  --trusted-artifact-root /absolute/path/to/training/run \
  --allow-pickle
```

Inference sources contain exactly the stored feature names/types/order. Loading
and prediction do not fit. The fixture includes an unseen category, handled by
its explicit `unknown_categories: ignore` policy. Outputs contain one finite
float64 `prediction` column.

The same native models support explicitly enabled, size-limited local Polars →
pandas training input with the `transfer` extra. Configured processing remains in
Polars. Unsupported/distributed routes reject before collecting their input.
Group-aware and temporal CV use the explicit protocols in [evaluation](evaluation.md).
